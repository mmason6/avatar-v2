import os
import time
import re

import numpy as np
import torch
import soundfile as sf

import constants as C
from app.session_state import SessionState
from models.gemma_runner import run_audio_image_joint, run_audio_transcription
from perception.audio_capture import record_wav_until_silence, resolve_arecord_device
from perception.camera_capture import capture_frame, start_camera_loop, get_recent_frames, wait_for_first_frame
from perception.obsbot_control import run_obsbot_camera_intent, settle_after_intent
from perception.obsbot_intent import (
    ObsbotCameraIntent,
    SemanticIntent,
    extract_semantic_camera_intent,
    semantic_to_direct_intent,
)
from perception.attention import (
    apply_attention_for_direct_intent,
    maybe_auto_return_from_task_focus,
    maybe_run_wake_orient,
    on_camera_search_finished,
)
from perception.target_search_service import TargetSearchService
from perception.visual_state import start_visual_perception
from models.model_manager import GPU_5070
from interpreter.formatter import split_response_into_chunks
from tts.piper_tts import speak_text
from app.web_server import start_web_server_thread, finalize_turn_for_ui

state = SessionState()
target_search_service = TargetSearchService(scene_index=state.scene_index)
_last_direct_ack_text = ""
_last_direct_ack_ts = 0.0
_last_direct_intent = ObsbotCameraIntent.NONE
_last_direct_intent_ts = 0.0
_pending_semantic_confirm: dict | None = None

_web_host = os.environ.get("AVATAR_WEB_HOST", "127.0.0.1")
_web_port = int(os.environ.get("AVATAR_WEB_PORT", "8080"))
_no_web = os.environ.get("AVATAR_NO_WEB", "").lower() in ("1", "true", "yes")
_web_ui = False if _no_web else start_web_server_thread(state, host=_web_host, port=_web_port)

start_camera_loop()
wait_for_first_frame()
resolve_arecord_device()
start_visual_perception(state)


def _audio_sink_local() -> bool:
    """
    True  -> Piper plays via sounddevice on the server.
    False -> WAV written only; TTS + lip-sync in the browser (when web UI is up).

    AVATAR_AUDIO_SINK=local   — always use speakers (even with web UI).
    AVATAR_AUDIO_SINK=browser — never use speakers (browser plays).
    Default — browser sink when embedded web server bound, else local speakers.
    """
    explicit = os.environ.get("AVATAR_AUDIO_SINK", "").strip().lower()
    if explicit == "local":
        return True
    if explicit == "browser":
        return False
    return not _web_ui


def _cooldown_after_browser_tts_if_needed(*, used_local_speakers: bool, had_audio: bool) -> None:
    """
    Browser TTS plays through the machine speakers; arecord often uses plughw and does not share
    Pulse mute. Wait ~WAV length so the next listen does not capture the avatar's line as user speech.
    """
    if used_local_speakers or not had_audio:
        return
    path = C.LAST_TTS_WAV_PATH
    if not os.path.isfile(path):
        return
    try:
        data, sr = sf.read(path)
        if sr <= 0:
            return
        dur = float(len(data)) / float(sr)
    except OSError:
        return
    wait = dur + C.BROWSER_TTS_ACOUSTIC_TAIL_S
    print(
        f"[{time.strftime('%H:%M:%S')}] Acoustic guard: waiting {wait:.2f}s "
        f"(browser TTS ~{dur:.2f}s + tail) before next listen..."
    )
    time.sleep(wait)


def clean_for_speech(text: str) -> str:
    text = re.sub(r"\$.*?\$", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def direct_ack_for_intent(intent: ObsbotCameraIntent) -> str:
    acks = {
        ObsbotCameraIntent.TILT_UP_10: "Tilting up now.",
        ObsbotCameraIntent.TILT_DOWN_10: "Tilting down now.",
        ObsbotCameraIntent.PAN_LEFT_10: "Panning left now.",
        ObsbotCameraIntent.PAN_RIGHT_10: "Panning right now.",
        ObsbotCameraIntent.ZOOM_IN: "Zooming in now.",
        ObsbotCameraIntent.ZOOM_OUT: "Zooming out now.",
        ObsbotCameraIntent.STOP_AI: "Stopping camera motion.",
        ObsbotCameraIntent.RECENTER_HOME: "Recentering now.",
        ObsbotCameraIntent.LOOK_AROUND: "Looking around now.",
        ObsbotCameraIntent.LOOK_FOR_SPEAKER: "Searching for the speaker now.",
        ObsbotCameraIntent.TRACK_HUMAN: "Resuming human tracking.",
    }
    return acks.get(intent, "Camera command executed.")


def _frames_for_attention():
    recent = get_recent_frames()
    if recent:
        return recent
    return [capture_frame()]


def should_suppress_direct_ack(ack_text: str, now_ts: float) -> bool:
    global _last_direct_ack_text, _last_direct_ack_ts
    suppress = ack_text == _last_direct_ack_text and (now_ts - _last_direct_ack_ts) <= C.INTENT_REPEAT_WINDOW_S
    _last_direct_ack_text = ack_text
    _last_direct_ack_ts = now_ts
    return suppress


def should_execute_direct_intent(intent: ObsbotCameraIntent, now_ts: float) -> bool:
    global _last_direct_intent, _last_direct_intent_ts
    if (
        intent == _last_direct_intent
        and (now_ts - _last_direct_intent_ts) <= C.INTENT_ACTION_COOLDOWN_S
    ):
        return False
    _last_direct_intent = intent
    _last_direct_intent_ts = now_ts
    return True


def _is_affirmative(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in {"yes", "yeah", "yep", "correct", "do it", "please do", "affirmative"}


def _is_negative(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in {"no", "nope", "dont", "don't", "stop", "cancel", "negative"}

def wav_amplitude_stats(path: str) -> tuple[float, float, float]:
    """Return (duration_s, peak_abs, rms) for samples in [-1, 1]."""
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    n = len(data)
    if n == 0:
        return 0.0, 0.0, 0.0
    dur = n / float(sr)
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(np.square(data))))
    return dur, peak, rms


def log_memory_snapshot(
    state,
    transcript,
    interpreter,
    visual,
    focus,
    memory_update,
    response,
    *,
    mic_capture_note: str | None = None,
):
    with open(C.MEMORY_LOG_FILENAME, "a") as f:
        f.write("\n====================\n")
        f.write(f"TIME: {time.strftime('%H:%M:%S')}\n\n")

        f.write("TRANSCRIPT:\n")
        f.write((transcript or "None") + "\n\n")

        if mic_capture_note:
            f.write("MIC_CAPTURE (level check — not word-level ASR):\n")
            f.write(mic_capture_note + "\n\n")

        f.write("INTERPRETER:\n")
        f.write((interpreter or "None") + "\n\n")

        f.write("VISUAL STATE:\n")
        f.write((visual or "None") + "\n\n")

        f.write("CURRENT FOCUS:\n")
        f.write((focus or "None") + "\n\n")

        f.write("MEMORY UPDATE:\n")
        f.write((memory_update or "None") + "\n\n")

        f.write("RESPONSE:\n")
        f.write((response or "None") + "\n\n")

        f.write("WORKING MEMORY:\n")
        f.write(state.memory.get_active_summary() + "\n")


def print_vram():
    device = torch.device(f"cuda:{GPU_5070}")
    print(f"[{time.strftime('%H:%M:%S')}] VRAM allocated: {torch.cuda.memory_allocated(device) / C.VRAM_GIB_DIVISOR:.2f} GB")
    print(f"[{time.strftime('%H:%M:%S')}] VRAM reserved:  {torch.cuda.memory_reserved(device) / C.VRAM_GIB_DIVISOR:.2f} GB")

def visual_state_changed(previous: str, current: str) -> bool:
    prev = (previous or "").strip().lower()
    curr = (current or "").strip().lower()

    if not curr:
        return False

    if not prev:
        return True

    return prev != curr


def split_interpreter_visual_response(text: str):
    interpreter = ""
    visual = ""
    focus = ""
    memory_update = ""
    response = ""

    try:
        parts = text.split("INTERPRETER:")[1]

        if "VISUAL_STATE:" in parts:
            interpreter, parts = parts.split("VISUAL_STATE:", 1)
        if "CURRENT_FOCUS:" in parts:
            visual, parts = parts.split("CURRENT_FOCUS:", 1)
        if "MEMORY_UPDATE:" in parts:
            focus, parts = parts.split("MEMORY_UPDATE:", 1)
        if "RESPONSE:" in parts:
            memory_update, response = parts.split("RESPONSE:", 1)

        interpreter = interpreter.strip()
        visual = visual.strip()
        focus = focus.strip()
        memory_update = memory_update.strip()
        response = response.strip()

    except Exception:
        return "", "", "", "", text

    return interpreter, visual, focus, memory_update, response


_RE_IDENTITY_CORRECTION_CTX = re.compile(C.IDENTITY_CORRECTION_CONTEXT_PATTERN, re.I)


def _signals_name_correction(memory_update_text: str, interpreter_text: str) -> bool:
    return bool(_RE_IDENTITY_CORRECTION_CTX.search(f"{memory_update_text or ''} {interpreter_text or ''}"))


def _combined_text_signals_identity(memory_update_text: str, interpreter_text: str) -> bool:
    combined = f"{memory_update_text or ''} {interpreter_text or ''}"
    if re.search(C.IDENTITY_NAME_PATTERN, combined, re.I):
        return True
    if re.search(C.IDENTITY_NAME_PATTERN_INTRO_AS, combined, re.I):
        return True
    if re.search(C.IDENTITY_NAME_PATTERN_QUOTED_AFTER_INTRO, combined, re.I):
        return True
    if _signals_name_correction(memory_update_text, interpreter_text):
        return True
    low = combined.lower()
    if "introduced" in low and " as " in low:
        return True
    return False


def _is_valid_person_name(name: str) -> bool:
    n = (name or "").strip().lower()
    if len(n) < 2:
        return False
    return n not in C.IDENTITY_NAME_FALSE_POSITIVES


def _extract_stated_name(memory_update_text: str, interpreter_text: str) -> str | None:
    """Prefer intro/quoted patterns on MEMORY_UPDATE first; avoid 'I am doing' from interpreter."""
    mu = (memory_update_text or "").strip()
    inter = (interpreter_text or "").strip()
    combined = f"{mu}\n{inter}"

    def _try_patterns_on(text: str, patterns: tuple) -> str | None:
        for pat in patterns:
            m = re.search(pat, text, re.I)
            if m:
                name = m.group(1).strip().strip('"').strip("'")
                if 0 < len(name) <= C.IDENTITY_NAME_MAX_LEN and _is_valid_person_name(name):
                    return name
        return None

    correction_first = (
        C.IDENTITY_NAME_PATTERN_ITS_VERSUS_NOT,
        C.IDENTITY_NAME_PATTERN_CORRECTION_NAME_IS,
        C.IDENTITY_NAME_PATTERN_PREFERRED_OR_REAL_NAME,
    )
    if _signals_name_correction(mu, inter):
        got = _try_patterns_on(combined, correction_first)
        if got:
            return got

    hi_trust = (C.IDENTITY_NAME_PATTERN_INTRO_AS, C.IDENTITY_NAME_PATTERN_QUOTED_AFTER_INTRO)
    for chunk in (mu, inter):
        got = _try_patterns_on(chunk, hi_trust)
        if got:
            return got

    loose = (C.IDENTITY_NAME_PATTERN,)
    for chunk in (mu,):
        got = _try_patterns_on(chunk, loose)
        if got:
            return got

    got = _try_patterns_on(inter, loose)
    if got:
        return got
    return None


def merge_identity_memory(state, memory_update_text: str, interpreter_text: str) -> None:
    raw = (memory_update_text or "").strip()
    inter = (interpreter_text or "").strip()
    mu = "" if (not raw or raw.upper() == C.NONE_SENTINEL) else raw

    if mu:
        facts = state.identity_memory.setdefault("facts", [])
        if mu not in facts:
            facts.append(mu)
        while len(facts) > C.IDENTITY_FACTS_MAX_STORED:
            facts.pop(0)

    if not mu and not inter:
        return
    if not mu and not _combined_text_signals_identity("", inter):
        return

    name = _extract_stated_name(mu, inter)
    if name and _is_valid_person_name(name):
        state.identity_memory["name"] = name


def update_session_context_from_turn(state, focus_text: str, memory_update_text: str) -> None:
    if focus_text and focus_text.strip().upper() != C.NONE_SENTINEL:
        state.memory.set_context(C.CONTEXT_TAG_CURRENT_FOCUS)
    elif memory_update_text and memory_update_text.strip().upper() != C.NONE_SENTINEL:
        state.memory.set_context(C.CONTEXT_TAG_LEARNED_FACT)
    else:
        state.memory.set_context(C.MEMORY_DEFAULT_CONTEXT)


print("AI Avatar V2 Gemma test ready. Speak anytime. Press Ctrl+C to quit.")
if C.JOINT_RUN_SEPARATE_TRANSCRIPTION:
    print(
        "Per-turn speech transcription before joint reasoning is ON "
        "(set AVATAR_JOINT_TRANSCRIBE=0 to skip that pass and save time)."
    )
if _no_web:
    print("AVATAR_NO_WEB set — no embedded web server; Piper uses local speakers only.")
elif _web_ui:
    sink = os.environ.get("AVATAR_AUDIO_SINK", "").strip().lower() or "default (browser if web up)"
    print(
        f"Open http://{_web_host}:{_web_port}/ for the UI "
        f"(TTS/lip-sync sink: {sink}; set AVATAR_AUDIO_SINK=local for server speakers only)."
    )
else:
    print("Web UI disabled (port busy or error); Piper uses local speakers only.")

if C.OBSBOT_CONTROL_ENABLED and C.OBSBOT_CONTROL_CLI:
    print(
        f"OBSBOT hardware control: CLI={C.OBSBOT_CONTROL_CLI!r}. "
        "Phrases like ‘look around’ / ‘focus on the whiteboard’ run before frame capture; "
        "requires per-turn ASR (AVATAR_JOINT_TRANSCRIBE=1). See https://www.obsbot.com/sdk"
    )

while True:
    turn_start = time.time()

    try:
        print(f"\n[{time.strftime('%H:%M:%S')}] Listening...")
        listen_start = time.time()

        state.foreground_active = True
        record_wav_until_silence(C.INPUT_AUDIO_PATH)

        print(f"[{time.strftime('%H:%M:%S')}] Audio captured in {time.time() - listen_start:.2f}s")

        dur_s, peak, rms = wav_amplitude_stats(C.INPUT_AUDIO_PATH)
        weak = peak < C.AUDIO_WEAK_PEAK_WARN
        mic_note = (
            f"duration={dur_s:.2f}s peak={peak:.5f} rms={rms:.5f}. "
            "WAV is passed to Gemma as raw audio; TRANSCRIPT line uses ASR when enabled. "
        )
        if weak:
            mic_note += (
                f"WARNING: peak < {C.AUDIO_WEAK_PEAK_WARN} — likely silence or wrong device "
                f"(try arecord -l; check AVATAR_CAMERA_INDEX matches /dev/videoN, or set AVATAR_ALSA_DEVICE)."
            )
        else:
            mic_note += "Levels look usable."

        print(
            f"[{time.strftime('%H:%M:%S')}] Mic file: {dur_s:.2f}s  peak={peak:.4f}  rms={rms:.4f}"
            + (
                "  <<< WEAK — check mic / AVATAR_CAMERA_INDEX or AVATAR_ALSA_DEVICE"
                if weak
                else ""
            )
        )

        asr_text = ""
        if C.JOINT_RUN_SEPARATE_TRANSCRIPTION:
            print(f"[{time.strftime('%H:%M:%S')}] Transcribing speech (separate ASR pass)...")
            asr_start = time.time()
            try:
                asr_text = (run_audio_transcription(C.INPUT_AUDIO_PATH) or "").strip()
            except Exception as exc:
                print(f"[{time.strftime('%H:%M:%S')}] Transcription failed: {exc}")
                asr_text = ""
            print(
                f"[{time.strftime('%H:%M:%S')}] Transcription finished in {time.time() - asr_start:.2f}s "
                f"({len(asr_text)} chars)."
            )
            if asr_text and asr_text != C.ASR_NO_SPEECH_SENTINEL:
                preview = asr_text[:200] + ("…" if len(asr_text) > 200 else "")
                print(f"[{time.strftime('%H:%M:%S')}] ASR: {preview}")
            elif asr_text == C.ASR_NO_SPEECH_SENTINEL:
                print(f"[{time.strftime('%H:%M:%S')}] ASR: (no intelligible speech)")
        else:
            print(f"[{time.strftime('%H:%M:%S')}] Skipping separate ASR (AVATAR_JOINT_TRANSCRIBE=0).")

        if asr_text == C.ASR_NO_SPEECH_SENTINEL:
            transcript_text = C.NO_SPEECH_DETECTED_PLACEHOLDER
            transcript_for_joint = None
        elif asr_text:
            transcript_text = asr_text
            transcript_for_joint = asr_text
        else:
            transcript_text = C.JOINT_MODE_TRANSCRIPT_PLACEHOLDER
            transcript_for_joint = None

        maybe_auto_return_from_task_focus(state, transcript_for_joint)

        route = "conversation"
        direct_intent = ObsbotCameraIntent.NONE
        semantic = SemanticIntent(intent_type="conversation", confidence=0.0)
        now_ts = time.time()
        consumed_before_llm = False

        if transcript_for_joint and _pending_semantic_confirm:
            if now_ts <= float(_pending_semantic_confirm.get("expires_at", 0.0)):
                if _is_affirmative(transcript_for_joint):
                    semantic = _pending_semantic_confirm.get("semantic", semantic)
                    _pending_semantic_confirm = None
                elif _is_negative(transcript_for_joint):
                    _pending_semantic_confirm = None
                    semantic = SemanticIntent(intent_type="camera_direct_move", action="stop", confidence=1.0)
                else:
                    response_text = _pending_semantic_confirm.get(
                        "question", "Do you want me to execute that camera command?"
                    )
                    interpreter_text = "Awaiting intent confirmation."
                    visual_state_text = "Pending camera intent clarification."
                    focus_text = "Clarify camera intent"
                    memory_update_text = "NONE"
                    consumed_before_llm = True
            else:
                _pending_semantic_confirm = None

        if transcript_for_joint and not consumed_before_llm and semantic.intent_type == "conversation":
            semantic = extract_semantic_camera_intent(
                transcript_for_joint,
                recent_context=state.memory.get_active_summary(),
                use_model_assist=True,
            )

        if transcript_for_joint and not consumed_before_llm:
            direct_intent = semantic_to_direct_intent(semantic)
            if direct_intent != ObsbotCameraIntent.NONE:
                if semantic.confidence >= C.INTENT_HIGH_CONFIDENCE:
                    route = "camera_direct"
                elif (
                    semantic.confidence >= C.INTENT_MEDIUM_CONFIDENCE
                    or semantic.needs_clarification
                ):
                    q = semantic.clarification_question or f"Do you want me to {semantic.action.replace('_', ' ')}?"
                    _pending_semantic_confirm = {
                        "semantic": semantic,
                        "question": q,
                        "expires_at": now_ts + C.INTENT_CONFIRM_TIMEOUT_S,
                    }
                    response_text = q
                    interpreter_text = "Semantic router requested direct-intent clarification."
                    visual_state_text = "Pending camera direct command confirmation."
                    focus_text = "Clarify camera command"
                    memory_update_text = "NONE"
                    consumed_before_llm = True
                else:
                    route = "conversation"
            elif semantic.intent_type == "camera_search_target" or getattr(target_search_service, "pending", None):
                if semantic.intent_type == "camera_search_target" and semantic.confidence >= C.INTENT_HIGH_CONFIDENCE:
                    route = "camera_search"
                elif getattr(target_search_service, "pending", None):
                    route = "camera_search"
                elif (
                    semantic.confidence >= C.INTENT_MEDIUM_CONFIDENCE
                    or semantic.needs_clarification
                ):
                    q = semantic.clarification_question or "Do you want me to use the camera to find that?"
                    _pending_semantic_confirm = {
                        "semantic": semantic,
                        "question": q,
                        "expires_at": now_ts + C.INTENT_CONFIRM_TIMEOUT_S,
                    }
                    response_text = q
                    interpreter_text = "Semantic router requested search-intent clarification."
                    visual_state_text = "Pending camera search confirmation."
                    focus_text = "Clarify camera search"
                    memory_update_text = "NONE"
                    consumed_before_llm = True
                else:
                    route = "conversation"
            else:
                route = "conversation"

        print(
            f"[{time.strftime('%H:%M:%S')}] Intent routing: transcript={transcript_for_joint!r} "
            f"semantic={semantic.intent_type}/{semantic.action} conf={semantic.confidence:.2f} "
            f"direct={direct_intent.value} route={route} consumed_before_llm={1 if consumed_before_llm else 0}"
        )

        if (
            C.ATTENTION_ENABLED
            and C.ATTENTION_WAKE_ORIENT_ENABLED
            and transcript_for_joint
            and not consumed_before_llm
            and route == "conversation"
        ):
            maybe_run_wake_orient(state, frame_provider=_frames_for_attention)

        if consumed_before_llm:
            state.last_transcript = transcript_text
            state.last_interpreter = interpreter_text
            state.last_response_text = response_text
            state.last_visual_state = visual_state_text
            state.last_memory_update = memory_update_text
            state.last_focus_text = focus_text

            state.memory.decay()
            if focus_text and focus_text.upper() != C.NONE_SENTINEL:
                state.memory.add_artifact(
                    focus_text,
                    context_tag=C.CONTEXT_TAG_CURRENT_FOCUS,
                    importance=C.IMPORTANCE_CURRENT_FOCUS,
                    reinforcement=C.REINFORCEMENT_CURRENT_FOCUS,
                )
            update_session_context_from_turn(state, focus_text, memory_update_text)

            log_memory_snapshot(
                state,
                transcript_text,
                interpreter_text,
                visual_state_text,
                focus_text,
                memory_update_text,
                response_text,
                mic_capture_note=mic_note + " route=semantic_clarify consumed_before_llm=1.",
            )
            speak_text_start = time.time()
            cleaned = clean_for_speech(response_text)
            play_local = _audio_sink_local()
            audio_ok = speak_text(cleaned, play_local=play_local)
            print(f"[{time.strftime('%H:%M:%S')}] TTS returned in {time.time() - speak_text_start:.2f}s")
            finalize_turn_for_ui(
                state,
                transcript=transcript_text,
                interpreter=interpreter_text,
                perception=visual_state_text,
                focus=focus_text,
                memory_update=memory_update_text,
                response=response_text,
                has_audio=audio_ok,
            )
            _cooldown_after_browser_tts_if_needed(used_local_speakers=play_local, had_audio=bool(audio_ok))
            state.foreground_active = False
            print_vram()
            print(f"\n[{time.strftime('%H:%M:%S')}] Turn complete in {time.time() - turn_start:.2f}s")
            print("Ready for next turn.")
            continue

        if route == "camera_direct" and transcript_for_joint:
            print(f"[{time.strftime('%H:%M:%S')}] Camera direct intent: {direct_intent.value}")
            if should_execute_direct_intent(direct_intent, time.time()):
                if run_obsbot_camera_intent(direct_intent):
                    settle_after_intent(direct_intent)
            if C.ATTENTION_ENABLED and direct_intent in (
                ObsbotCameraIntent.STOP_AI,
                ObsbotCameraIntent.TRACK_HUMAN,
            ):
                apply_attention_for_direct_intent(state, direct_intent)
            mic_note = mic_note + f" OBSBOT intent={direct_intent.value}."

            ack_text = direct_ack_for_intent(direct_intent)
            suppress_ack = should_suppress_direct_ack(ack_text, time.time())
            response_text = ack_text
            interpreter_text = f"Direct camera command: {direct_intent.value}."
            visual_state_text = "Camera direct command executed."
            focus_text = "Camera direct control"
            memory_update_text = "NONE"

            state.last_transcript = transcript_text
            state.last_interpreter = interpreter_text
            state.last_response_text = response_text
            state.last_visual_state = visual_state_text
            state.last_memory_update = memory_update_text
            state.last_focus_text = focus_text

            state.memory.decay()
            if focus_text and focus_text.upper() != C.NONE_SENTINEL:
                state.memory.add_artifact(
                    focus_text,
                    context_tag=C.CONTEXT_TAG_CURRENT_FOCUS,
                    importance=C.IMPORTANCE_CURRENT_FOCUS,
                    reinforcement=C.REINFORCEMENT_CURRENT_FOCUS,
                )
            update_session_context_from_turn(state, focus_text, memory_update_text)

            print("\nTRANSCRIPT\n")
            print(state.last_transcript)
            print("\nINTERPRETER\n")
            print(state.last_interpreter)
            print("\nVISUAL STATE\n")
            print(state.last_visual_state)
            print("\nWORKING MEMORY\n")
            print(state.memory.get_active_summary())
            print("\nRESPONSE\n")
            print(state.last_response_text)

            log_memory_snapshot(
                state,
                transcript_text,
                interpreter_text,
                visual_state_text,
                focus_text,
                memory_update_text,
                response_text,
                mic_capture_note=mic_note + " route=camera_direct consumed_before_llm=1.",
            )

            play_local = _audio_sink_local()
            audio_ok = False
            if not suppress_ack and response_text.strip():
                speak_text_start = time.time()
                cleaned = clean_for_speech(response_text)
                audio_ok = speak_text(cleaned, play_local=play_local)
                print(f"[{time.strftime('%H:%M:%S')}] TTS returned in {time.time() - speak_text_start:.2f}s")

            finalize_turn_for_ui(
                state,
                transcript=transcript_text,
                interpreter=interpreter_text,
                perception=visual_state_text,
                focus=focus_text,
                memory_update=memory_update_text,
                response=response_text,
                has_audio=audio_ok,
            )
            _cooldown_after_browser_tts_if_needed(used_local_speakers=play_local, had_audio=bool(audio_ok))

            state.foreground_active = False
            print_vram()
            print(f"\n[{time.strftime('%H:%M:%S')}] Turn complete in {time.time() - turn_start:.2f}s")
            print("Ready for next turn.")
            continue

        if transcript_for_joint and route == "camera_search":
            search_result = target_search_service.handle_transcript(
                transcript_for_joint,
                identity_memory=state.identity_memory,
            )
            if search_result.handled:
                if C.ATTENTION_ENABLED:
                    st = getattr(search_result, "search_status", "") or ""
                    if st in ("found", "ambiguous", "needs_confirmation"):
                        on_camera_search_finished(state, success=True)
                    else:
                        on_camera_search_finished(state, success=False)
                interpreter_text = search_result.interpreter_text or "Camera action requested."
                visual_state_text = search_result.visual_state_text or "NONE"
                focus_text = search_result.focus_text or "NONE"
                memory_update_text = search_result.memory_update_text or "NONE"
                response_text = search_result.response_text or "Done."

                state.last_transcript = transcript_text
                state.last_interpreter = interpreter_text
                state.last_response_text = response_text
                state.last_visual_state = visual_state_text
                state.last_memory_update = memory_update_text
                state.last_focus_text = focus_text

                state.memory.decay()
                if memory_update_text and memory_update_text.upper() != C.NONE_SENTINEL:
                    state.memory.add_artifact(
                        memory_update_text,
                        context_tag=C.CONTEXT_TAG_LEARNED_FACT,
                        importance=C.IMPORTANCE_LEARNED_FACT,
                        reinforcement=C.REINFORCEMENT_LEARNED_FACT,
                    )
                if focus_text and focus_text.upper() != C.NONE_SENTINEL:
                    state.memory.add_artifact(
                        focus_text,
                        context_tag=C.CONTEXT_TAG_CURRENT_FOCUS,
                        importance=C.IMPORTANCE_CURRENT_FOCUS,
                        reinforcement=C.REINFORCEMENT_CURRENT_FOCUS,
                    )
                update_session_context_from_turn(state, focus_text, memory_update_text)

                print("\nTRANSCRIPT\n")
                print(state.last_transcript)
                print("\nINTERPRETER\n")
                print(state.last_interpreter)
                print("\nVISUAL STATE\n")
                print(state.last_visual_state)
                print("\nWORKING MEMORY\n")
                print(state.memory.get_active_summary())
                print("\nRESPONSE\n")
                print(state.last_response_text)

                log_memory_snapshot(
                    state,
                    transcript_text,
                    interpreter_text,
                    visual_state_text,
                    focus_text,
                    memory_update_text,
                    response_text,
                    mic_capture_note=mic_note + " route=camera_search consumed_before_llm=1.",
                )

                speak_text_start = time.time()
                cleaned = clean_for_speech(response_text)
                play_local = _audio_sink_local()
                audio_ok = speak_text(cleaned, play_local=play_local)
                print(f"[{time.strftime('%H:%M:%S')}] TTS returned in {time.time() - speak_text_start:.2f}s")

                finalize_turn_for_ui(
                    state,
                    transcript=transcript_text,
                    interpreter=interpreter_text,
                    perception=visual_state_text,
                    focus=focus_text,
                    memory_update=memory_update_text,
                    response=response_text,
                    has_audio=audio_ok,
                )
                _cooldown_after_browser_tts_if_needed(used_local_speakers=play_local, had_audio=bool(audio_ok))

                state.foreground_active = False
                print_vram()
                print(f"\n[{time.strftime('%H:%M:%S')}] Turn complete in {time.time() - turn_start:.2f}s")
                print("Ready for next turn.")
                continue

        print(f"[{time.strftime('%H:%M:%S')}] Capturing frame...")
        frame_start = time.time()
        recent_frames = get_recent_frames()
        if recent_frames:
            image = recent_frames   # list of PIL images
        else:
            image = capture_frame()  # single PIL image fallback
        print(f"[{time.strftime('%H:%M:%S')}] Frame captured in {time.time() - frame_start:.2f}s")

        memory_summary = state.memory.get_active_summary()

        # Joint model: images + WAV + optional verbatim transcript in the text instructions.
        # Web UI only affects Piper playback, not capture (see AVATAR_AUDIO_SINK).
        print(f"[{time.strftime('%H:%M:%S')}] Running joint audio + image reasoning...")
        reasoning_start = time.time()

        reply_text = run_audio_image_joint(
            image,
            C.INPUT_AUDIO_PATH,
            working_memory=memory_summary,
            identity_memory=state.identity_memory,
            transcript_hint=transcript_for_joint,
        )
        print(f"[{time.strftime('%H:%M:%S')}] Reasoning returned in {time.time() - reasoning_start:.2f}s")

        interpreter_text, visual_state_text, focus_text, memory_update_text, response_text = split_interpreter_visual_response(reply_text)
        chunks = split_response_into_chunks(response_text, max_chars=C.TTS_CHUNK_MAX_CHARS)

        previous_visual_state = state.last_visual_state

        state.last_transcript = transcript_text
        state.last_interpreter = interpreter_text
        state.last_response_text = response_text
        state.last_visual_state = visual_state_text
        state.last_memory_update = memory_update_text
        state.last_focus_text = focus_text

        state.memory.decay()

        if visual_state_text:
            if visual_state_changed(previous_visual_state, visual_state_text):
                state.memory.add_artifact(
                    visual_state_text,
                    context_tag=C.CONTEXT_TAG_VISUAL_SCENE,
                    importance=C.IMPORTANCE_VISUAL_CHANGED,
                    reinforcement=C.REINFORCEMENT_VISUAL_CHANGED,
                )
            else:
                state.memory.add_artifact(
                    visual_state_text,
                    context_tag=C.CONTEXT_TAG_VISUAL_SCENE,
                    importance=C.IMPORTANCE_VISUAL_UNCHANGED,
                    reinforcement=C.REINFORCEMENT_VISUAL_UNCHANGED,
                )

        mu_stored = (memory_update_text or "").strip()
        mu_ok = mu_stored and mu_stored.upper() != C.NONE_SENTINEL
        inter_stored = (interpreter_text or "").strip()
        if mu_ok:
            is_id = _combined_text_signals_identity(memory_update_text, interpreter_text)
            state.memory.add_artifact(
                memory_update_text,
                context_tag=C.CONTEXT_TAG_LEARNED_FACT,
                importance=C.IMPORTANCE_LEARNED_FACT_IDENTITY if is_id else C.IMPORTANCE_LEARNED_FACT,
                reinforcement=C.REINFORCEMENT_LEARNED_FACT_IDENTITY if is_id else C.REINFORCEMENT_LEARNED_FACT,
            )
        if mu_ok or _combined_text_signals_identity(
            "" if not mu_ok else mu_stored, inter_stored
        ):
            merge_identity_memory(state, memory_update_text or "", interpreter_text or "")

        if focus_text and focus_text.upper() != C.NONE_SENTINEL:
            state.memory.add_artifact(
                focus_text,
                context_tag=C.CONTEXT_TAG_CURRENT_FOCUS,
                importance=C.IMPORTANCE_CURRENT_FOCUS,
                reinforcement=C.REINFORCEMENT_CURRENT_FOCUS,
            )

        update_session_context_from_turn(state, focus_text, memory_update_text)

        print("\nTRANSCRIPT\n")
        print(state.last_transcript)

        print("\nINTERPRETER\n")
        print(state.last_interpreter)

        print("\nVISUAL STATE\n")
        print(state.last_visual_state)

        print("\nWORKING MEMORY\n")
        print(state.memory.get_active_summary())

        print("\nRESPONSE\n")
        print(state.last_response_text)

        print("\nCHUNKS\n")
        for i, chunk in enumerate(chunks, 1):
            print(f"{i}. {chunk}")

        log_memory_snapshot(
            state,
            transcript_text,
            interpreter_text,
            visual_state_text,
            focus_text,
            memory_update_text,
            response_text,
            mic_capture_note=mic_note,
        )

        speak_text_start = time.time()
        cleaned = clean_for_speech(response_text)
        play_local = _audio_sink_local()
        audio_ok = speak_text(cleaned, play_local=play_local)
        print(f"[{time.strftime('%H:%M:%S')}] TTS returned in {time.time() - speak_text_start:.2f}s")

        finalize_turn_for_ui(
            state,
            transcript=transcript_text,
            interpreter=interpreter_text,
            perception=visual_state_text,
            focus=focus_text,
            memory_update=memory_update_text,
            response=response_text,
            has_audio=audio_ok,
        )

        _cooldown_after_browser_tts_if_needed(used_local_speakers=play_local, had_audio=bool(audio_ok))

        state.foreground_active = False

        print_vram()
        print(f"\n[{time.strftime('%H:%M:%S')}] Turn complete in {time.time() - turn_start:.2f}s")
        print("Ready for next turn.")

    except RuntimeError as e:
        state.foreground_active = False
        print(f"\n[{time.strftime('%H:%M:%S')}] {e}")
        print("Listening again...")
        continue

    except KeyboardInterrupt:
        state.foreground_active = False
        print("\nExiting.")
        break

    finally:
        state.last_turn_end_ts = time.time()
