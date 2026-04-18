"""
Project-wide tunables and fixed policy values. No imports from app/models/perception.
"""

import os
import pathlib

_PROJECT_ROOT = pathlib.Path(__file__).resolve().parent

# --- Paths (audio I/O, models, logs) ---
INPUT_AUDIO_PATH = "/home/malmason/live_test.wav"

# Last Piper output (WAV) for browser lip-sync; overwritten each spoken turn when web UI is used.
RUNTIME_DIR = _PROJECT_ROOT / "runtime"
LAST_TTS_WAV_PATH = str(RUNTIME_DIR / "last_tts.wav")
MEMORY_LOG_FILENAME = "memory_log.txt"
MEMORY_TRACE_FILENAME = "memory_trace.txt"
GEMMA_MODEL_PATH = "/home/malmason/models/gemma-e2b-it"

PIPER_BIN = "/home/malmason/avatar-v2/piper/runtime/piper"
PIPER_MODEL = "/home/malmason/avatar-v2/piper/models/en_GB-southern_english_female-low.onnx"
PIPER_LIB_DIR = "/home/malmason/avatar-v2/piper/runtime"

# --- Placeholders / sentinels ---
NONE_SENTINEL = "NONE"
JOINT_MODE_TRANSCRIPT_PLACEHOLDER = "JOINT_MODE_NO_SEPARATE_TRANSCRIPT"
NO_SPEECH_DETECTED_PLACEHOLDER = "No speech was clearly detected."
# Returned by run_audio_transcription when the clip has no intelligible speech (ASR sentinel).
ASR_NO_SPEECH_SENTINEL = "[NO_SPEECH]"
EMPTY_WORKING_MEMORY = "None"

# --- Model prompts (Gemma) ---
SYSTEM_PROMPT = (
    "You are a helpful assistant in a live, face-to-face style conversation. "
    "Never narrate how many images, frames, or photos you received, and never describe yourself as viewing a dataset, test, or experiment. "
    "Speak to the user directly as if you see them now. "
    "When they name or identify something they are holding or showing, trust their words over ambiguous video."
)

# --- Generation (Gemma) ---
TRANSCRIPTION_MAX_NEW_TOKENS = 1024
JOINT_MAX_NEW_TOKENS = 800
JOINT_MIN_NEW_TOKENS = 80
# Run run_audio_transcription() before each joint turn so logs get real text and the prompt includes a transcript.
# Set AVATAR_JOINT_TRANSCRIBE=0 for one fewer model pass (faster; TRANSCRIPT stays placeholder-only).
JOINT_RUN_SEPARATE_TRANSCRIPTION = os.environ.get("AVATAR_JOINT_TRANSCRIBE", "1").lower() not in ("0", "false", "no")
IMAGE_REASONING_MAX_NEW_TOKENS = 1000
IMAGE_REASONING_MIN_NEW_TOKENS_CONVERSATION = 60
IMAGE_REASONING_MIN_NEW_TOKENS_READING = 40

# --- Identity memory (main + gemma_runner.format_identity_for_prompt) ---
IDENTITY_FACTS_MAX_STORED = 12
IDENTITY_FACTS_IN_PROMPT_MAX = 6
IDENTITY_NAME_MAX_LEN = 50
IDENTITY_NAME_PATTERN = (
    r"\b(?:i am|i'm|i’m|call me|my name is|name is)\s+"
    r"([A-Za-z][A-Za-z'\-\s]{0,48}?)(?:[.!?,]|$)"
)

# Third-person / narrative self-intro often produced by the model in MEMORY_UPDATE.
IDENTITY_NAME_PATTERN_INTRO_AS = (
    r"(?:introduced themselves as|introduced himself as|introduced herself as|"
    r"(?:the )?user (?:has )?introduced themselves as|they (?:said|call themselves))\s+"
    r'[""]?'
    r"([A-Za-z][A-Za-z'\-]{0,48})"
    r'[""]?'
    r"(?:[.!?,]|$|\s)"
)

# Fallback: ... introduced themselves as "Mal" (ASCII quotes in model output)
IDENTITY_NAME_PATTERN_QUOTED_AFTER_INTRO = (
    r"introduced themselves as\s+[\"']([A-Za-z][A-Za-z'\-]{0,48})[\"']"
)

# Explicit corrections — prefer these over stale "introduced as …" when correction context matches.
IDENTITY_NAME_PATTERN_CORRECTION_NAME_IS = (
    r"(?:correct(?:ing|ed|ion)?|clarif(?:y|ies|ication))\s+(?:that\s+)?(?:my|their|the|a)\s+name\s+is\s+"
    r'[""]?'
    r"([A-Za-z][A-Za-z'\-]{0,48})"
    r'[""]?'
    r"(?:[.!?,]|$|\s)"
)
IDENTITY_NAME_PATTERN_PREFERRED_OR_REAL_NAME = (
    r"(?:(?:my|their|the|a)\s+)?(?:preferred|actual|real|true|correct)\s+name\s+is\s+"
    r'[""]?'
    r"([A-Za-z][A-Za-z'\-]{0,48})"
    r'[""]?'
    r"(?:[.!?,]|$|\s)"
)
# "it's Mal, not Maul" / "it is Mal not Maul"
IDENTITY_NAME_PATTERN_ITS_VERSUS_NOT = (
    r"\bit(?:'| i)s\s+"
    r'[""]?'
    r"([A-Za-z][A-Za-z'\-]{0,48})"
    r'[""]?'
    r"(?:\s*,\s*|\s+)not\s+[A-Za-z]"
)

# Broad signal that this turn is about fixing the stored name (used with merge from interpreter-only).
IDENTITY_CORRECTION_CONTEXT_PATTERN = (
    r"(?:correct(?:ing|ed|ion)?|clarif(?:y|ies|ication))\s+(?:that\s+)?(?:my|their|the|a)\s+name|"
    r"(?:(?:my|their|the|a)\s+)?(?:preferred|actual|real|true|correct)\s+name\s+is|"
    r"\bit(?:'| i)s\s+[\"']?[A-Za-z][A-Za-z'\-]*[\"']?\s*(?:,\s*)?not\s+|"
    r"\bnot\s+[A-Za-z][A-Za-z'\-]*\s*,?\s*(?:it(?:'| i)s|but|actually)\s+"
)

# Reject captures that are common English words (e.g. "doing" from "how I am doing" matching i am\s+).
IDENTITY_NAME_FALSE_POSITIVES = frozenset(
    {
        "doing",
        "going",
        "trying",
        "well",
        "fine",
        "good",
        "great",
        "glad",
        "happy",
        "sorry",
        "sure",
        "okay",
        "ok",
        "here",
        "back",
        "not",
        "just",
        "very",
        "really",
        "looking",
        "feeling",
        "speaking",
        "coming",
        "getting",
        "hoping",
        "working",
        "staying",
        "leaving",
        "taking",
        "making",
        "seeing",
        "hearing",
        "thinking",
        "nothing",
        "something",
        "anything",
        "everything",
        "someone",
        "anyone",
        "nobody",
        "everyone",
    }
)

# --- Memory artefacts (MemoryManager + main) ---
MEMORY_MAX_ACTIVE_ITEMS = 5
MEMORY_DECAY_AMOUNT = 0.1
MEMORY_MIN_REINFORCEMENT = 0.2
MEMORY_DEFAULT_CONTEXT = "general"

CONTEXT_TAG_VISUAL_SCENE = "visual_scene"
CONTEXT_TAG_LEARNED_FACT = "learned_fact"
CONTEXT_TAG_CURRENT_FOCUS = "current_focus"

IMPORTANCE_VISUAL_CHANGED = 0.6
REINFORCEMENT_VISUAL_CHANGED = 0.8
IMPORTANCE_VISUAL_UNCHANGED = 0.1
REINFORCEMENT_VISUAL_UNCHANGED = 0.1

IMPORTANCE_LEARNED_FACT = 1.0
REINFORCEMENT_LEARNED_FACT = 1.2

IMPORTANCE_LEARNED_FACT_IDENTITY = 1.5
REINFORCEMENT_LEARNED_FACT_IDENTITY = 1.8

IMPORTANCE_CURRENT_FOCUS = 0.7
REINFORCEMENT_CURRENT_FOCUS = 0.6

# --- TTS / response chunking ---
TTS_CHUNK_MAX_CHARS = 180

# --- Audio capture (record_wav_until_silence) ---
# Mic selection (see perception/audio_capture.resolve_arecord_device):
# - AVATAR_ALSA_DEVICE=plughw:N,0 — force a specific ALSA capture device (overrides auto).
# - AVATAR_AUDIO_FOLLOW_CAMERA=0 — do not match the USB gadget behind AVATAR_CAMERA_INDEX;
#   use ALSA device "default" instead when AVATAR_ALSA_DEVICE is unset.
# - With AVATAR_CAMERA_INDEX (below), default behavior is: find the ALSA card on the same
#   USB device as /dev/video{index} so OBSBOT-style camera+mic composites stay in sync.
# - For TTS echo muting: if you use plughw and Pulse mute does not affect arecord, try
#   AVATAR_ALSA_DEVICE=pulse (PipeWire-Pulse) so capture and mute use the same stack.
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1
AUDIO_SILENCE_THRESHOLD = 0.02
AUDIO_SILENCE_END_SECONDS = 1.2
AUDIO_MAX_RECORD_SECONDS = 300.0
AUDIO_CHUNK_FRAMES = 1024
# Peak below this on the saved WAV suggests silence / wrong device (float scale ~[-1,1]).
AUDIO_WEAK_PEAK_WARN = float(os.environ.get("AVATAR_AUDIO_WEAK_PEAK", "0.008"))
AUDIO_BYTES_PER_SAMPLE = 2
AUDIO_LEVEL_PRINT_INTERVAL_SECONDS = 0.25
# Print peak level periodically while recording (set AVATAR_AUDIO_LEVELS=0 to disable).
AUDIO_LEVELS_IN_TERMINAL = os.environ.get("AVATAR_AUDIO_LEVELS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)

# --- Camera ---
# Default full HD; higher resolution helps detail before the vision processor resizes. Override if the device struggles:
# AVATAR_CAMERA_WIDTH=1280 AVATAR_CAMERA_HEIGHT=720  or  AVATAR_CAMERA_WIDTH=640 AVATAR_CAMERA_HEIGHT=480
# Use the same index as OpenCV /dev/video{N} for the OBSBOT (audio follows this index unless overridden).
CAMERA_INDEX = int(os.environ.get("AVATAR_CAMERA_INDEX", "0"))
CAMERA_FRAME_WIDTH = int(os.environ.get("AVATAR_CAMERA_WIDTH", "1920"))
CAMERA_FRAME_HEIGHT = int(os.environ.get("AVATAR_CAMERA_HEIGHT", "1080"))
CAMERA_RECENT_FRAMES_BUFFER_MAXLEN = 60
CAMERA_RECENT_SECONDS = 1.5
CAMERA_RECENT_MAX_FRAMES = 5

# Wait until the async camera thread has produced at least one frame (startup).
CAMERA_FIRST_FRAME_TIMEOUT_S = 15.0
CAMERA_FIRST_FRAME_POLL_S = 0.05

# Blocking wait when grabbing a frame if none is ready yet (e.g. background visual loop).
CAMERA_CAPTURE_BLOCK_TIMEOUT_S = 10.0

# --- OBSBOT camera control (optional) ---
# Official SDK: https://www.obsbot.com/sdk — use libdev_v2.1.0_8/obsbot_cli (build per README) or another wrapper, then:
#   ./run_avatar_with_obsbot.sh
# or: export AVATAR_OBSBOT_CONTROL=1
#     export AVATAR_OBSBOT_CONTROL_CLI=/path/to/obsbot_cli
# Optional: copy .env.example to .env (sourced by run_avatar_with_obsbot.sh only).
# The CLI receives one token: normal | look-around | look-for-speaker |
#   pan-left-10 | pan-right-10 | tilt-up-10 | tilt-down-10 | zoom-in | zoom-out |
#   whiteboard | desk | closeup | upperbody | stop | recenter-home
OBSBOT_CONTROL_ENABLED = os.environ.get("AVATAR_OBSBOT_CONTROL", "0").strip().lower() not in (
    "0",
    "false",
    "no",
)
OBSBOT_CONTROL_CLI = os.environ.get("AVATAR_OBSBOT_CONTROL_CLI", "").strip()
OBSBOT_SETTLE_S = float(os.environ.get("AVATAR_OBSBOT_SETTLE_S", "1.0"))
OBSBOT_LOOK_AROUND_EXTRA_S = float(os.environ.get("AVATAR_OBSBOT_LOOK_AROUND_EXTRA_S", "2.0"))
OBSBOT_CONTROL_TIMEOUT_S = float(os.environ.get("AVATAR_OBSBOT_CONTROL_TIMEOUT_S", "60"))

# --- Semantic intent routing / pacing ---
INTENT_USE_MODEL_ASSIST = os.environ.get("AVATAR_INTENT_USE_MODEL_ASSIST", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
INTENT_HIGH_CONFIDENCE = float(os.environ.get("AVATAR_INTENT_HIGH_CONFIDENCE", "0.75"))
INTENT_MEDIUM_CONFIDENCE = float(os.environ.get("AVATAR_INTENT_MEDIUM_CONFIDENCE", "0.45"))
INTENT_ACTION_COOLDOWN_S = float(os.environ.get("AVATAR_INTENT_ACTION_COOLDOWN_S", "0.6"))
INTENT_REPEAT_WINDOW_S = float(os.environ.get("AVATAR_INTENT_REPEAT_WINDOW_S", "1.2"))
INTENT_CONFIRM_TIMEOUT_S = float(os.environ.get("AVATAR_INTENT_CONFIRM_TIMEOUT_S", "12.0"))

# --- PTZ target search / framing ---
# Natural language parsing for "look at X", "find X", plus follow-up disambiguation.
PTZ_SEARCH_ENABLED = os.environ.get("AVATAR_PTZ_SEARCH_ENABLED", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
# Confidence gate for accepting a detector candidate as plausible.
PTZ_SEARCH_MIN_CONFIDENCE = float(os.environ.get("AVATAR_PTZ_SEARCH_MIN_CONFIDENCE", "0.55"))
# If top two ranked candidates are close, ask clarification instead of guessing.
PTZ_SEARCH_AMBIGUITY_MARGIN = float(os.environ.get("AVATAR_PTZ_SEARCH_AMBIGUITY_MARGIN", "0.12"))
# Hard stop for active search sweep.
PTZ_SEARCH_MAX_DURATION_S = float(os.environ.get("AVATAR_PTZ_SEARCH_MAX_DURATION_S", "35.0"))
# Horizontal sweep extent in 10-degree steps to each side of the starting pose.
PTZ_SEARCH_SWEEP_SIDE_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_SWEEP_SIDE_STEPS", "2"))
# Sweep stride in 10-degree units (2 == 20 degrees per waypoint jump).
PTZ_SEARCH_YAW_STRIDE_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_YAW_STRIDE_STEPS", "2"))
PTZ_SEARCH_TILT_STRIDE_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_TILT_STRIDE_STEPS", "2"))
# Sweep ordering strategy: row-major (legacy) or interleaved (faster vertical coverage).
PTZ_SEARCH_SWEEP_PATTERN = os.environ.get("AVATAR_PTZ_SEARCH_SWEEP_PATTERN", "interleaved").strip().lower()
# Vertical sweep levels in 10-degree units (0=center, 1=up, -1=down).
PTZ_SEARCH_TILT_LEVELS = tuple(
    int(v.strip()) for v in os.environ.get("AVATAR_PTZ_SEARCH_TILT_LEVELS", "0,2,-2").split(",") if v.strip()
)
# "Look at me" deterministic sweep policy.
PTZ_SEARCH_ENABLE_HOME_NORMALIZE = os.environ.get("AVATAR_PTZ_SEARCH_ENABLE_HOME_NORMALIZE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
PTZ_SEARCH_HOME_YAW_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_HOME_YAW_STEPS", "0"))
PTZ_SEARCH_HOME_TILT_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_HOME_TILT_STEPS", "0"))
PTZ_SEARCH_HOME_ZOOM_OUT_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_HOME_ZOOM_OUT_STEPS", "2"))
PTZ_SEARCH_USE_ABSOLUTE_RECENTER = os.environ.get("AVATAR_PTZ_SEARCH_USE_ABSOLUTE_RECENTER", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
PTZ_SEARCH_YAW_STEP_DEG = int(os.environ.get("AVATAR_PTZ_SEARCH_YAW_STEP_DEG", "30"))
PTZ_SEARCH_MAX_ABS_YAW_DEG = int(os.environ.get("AVATAR_PTZ_SEARCH_MAX_ABS_YAW_DEG", "180"))
PTZ_SEARCH_PITCH_TIERS_DEG = tuple(
    int(v.strip()) for v in os.environ.get("AVATAR_PTZ_SEARCH_PITCH_TIERS_DEG", "0,20,-40,40").split(",") if v.strip()
)
PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION = os.environ.get("AVATAR_PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
# Safety cap for any reposition move, measured in 10-degree commands.
PTZ_SEARCH_MAX_REPOSITION_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_MAX_REPOSITION_STEPS", "8"))
# Motion smoothing delay after each nudge during scripted search.
PTZ_SEARCH_STEP_SETTLE_S = float(os.environ.get("AVATAR_PTZ_SEARCH_STEP_SETTLE_S", "0.20"))
# Framing policy based on detected normalized area of target bbox.
PTZ_SEARCH_MIN_TARGET_AREA = float(os.environ.get("AVATAR_PTZ_SEARCH_MIN_TARGET_AREA", "0.12"))
PTZ_SEARCH_MAX_TARGET_AREA = float(os.environ.get("AVATAR_PTZ_SEARCH_MAX_TARGET_AREA", "0.45"))
# How many zoom-in/out actions to allow while framing.
PTZ_SEARCH_MAX_ZOOM_STEPS = int(os.environ.get("AVATAR_PTZ_SEARCH_MAX_ZOOM_STEPS", "2"))
# Person re-identification thresholds for "look at me".
PTZ_SEARCH_PERSON_ID_CONFIDENCE = float(os.environ.get("AVATAR_PTZ_SEARCH_PERSON_ID_CONFIDENCE", "0.68"))
PTZ_SEARCH_PERSON_FALLBACK_CONFIDENCE = float(os.environ.get("AVATAR_PTZ_SEARCH_PERSON_FALLBACK_CONFIDENCE", "0.45"))

# --- Camera attention (state machine, wake-orient, scene index) ---
# All off by default — enable explicitly for human-like gaze behavior.
ATTENTION_ENABLED = os.environ.get("AVATAR_ATTENTION_ENABLED", "0").strip().lower() not in (
    "0",
    "false",
    "no",
)
ATTENTION_WAKE_ORIENT_ENABLED = os.environ.get("AVATAR_WAKE_ORIENT_ENABLED", "0").strip().lower() not in (
    "0",
    "false",
    "no",
)
ATTENTION_SCENE_INDEX_ENABLED = os.environ.get("AVATAR_SCENE_INDEX_ENABLED", "0").strip().lower() not in (
    "0",
    "false",
    "no",
)
# Seconds with no completed turn before "long idle" triggers wake-orient on next turn.
ATTENTION_IDLE_THRESHOLD_S = float(os.environ.get("AVATAR_ATTENTION_IDLE_THRESHOLD_S", "120.0"))
# Minimum time between wake-orient micro-scans (cooldown).
ATTENTION_WAKE_ORIENT_COOLDOWN_S = float(os.environ.get("AVATAR_WAKE_ORIENT_COOLDOWN_S", "300.0"))
# After a successful "look at X" framing, auto-return to human tracking after this many seconds.
ATTENTION_TASK_FOCUS_TIMEOUT_S = float(os.environ.get("AVATAR_TASK_FOCUS_TIMEOUT_S", "90.0"))
# Scene index entry lifetime (seconds).
ATTENTION_SCENE_INDEX_TTL_S = float(os.environ.get("AVATAR_SCENE_INDEX_TTL_S", "600.0"))
# Comma-separated anchor labels for wake-orient / sweep ingestion (normalized to lowercase).
ATTENTION_SCENE_ANCHORS = tuple(
    s.strip().lower()
    for s in os.environ.get(
        "AVATAR_SCENE_ANCHORS",
        "door,whiteboard,chair,desk,monitor,window",
    ).split(",")
    if s.strip()
)
# Max Gemma open-vocab calls per waypoint during wake-orient (caps cost).
ATTENTION_SCENE_INDEX_MAX_ANCHORS_PER_WAYPOINT = int(
    os.environ.get("AVATAR_SCENE_INDEX_MAX_ANCHORS_PER_WAYPOINT", "6")
)

# --- Background visual perception ---
VISUAL_STATE_BUFFER_MAXLEN = 5
VISUAL_FOREGROUND_POLL_SLEEP_S = 0.2
VISUAL_FOREGROUND_HOLD_EXTENSION_S = 10
VISUAL_STANDBY_LOOP_INTERVAL_S = 2

# --- Piper TTS ---
PIPER_SAMPLE_RATE = 16000
# Mute PulseAudio/PipeWire capture while Piper speaks so the camera mic does not pick up TTS echo.
# Requires `pactl` (PipeWire-Pulse or PulseAudio). AVATAR_PULSE_SOURCE=pactl source name; unset = @DEFAULT_SOURCE@
TTS_MUTE_MIC = os.environ.get("AVATAR_TTS_MUTE_MIC", "1").strip().lower() not in ("0", "false", "no")
TTS_PULSE_SOURCE = os.environ.get("AVATAR_PULSE_SOURCE", "").strip()
# After browser TTS, keep mic muted this many extra seconds (async unmute only; does not block playback).
TTS_MUTE_BROWSER_TAIL_S = float(os.environ.get("AVATAR_TTS_MUTE_BROWSER_TAIL", "0.35"))
# After local sd.play ends, wait this long before unmuting (room reverb / cheap speakers).
TTS_POST_PLAY_UNMUTE_DELAY_S = float(os.environ.get("AVATAR_TTS_POST_UNMUTE_DELAY", "0.35"))
# Force ALSA card index for amixer capture mute (when unset, derived from plughw used by arecord).
# If you use arecord -D pulse, Pulse mutes apply; if you use plughw:N,0, set this to N when auto fails.
TTS_ALSA_MUTE_CARD = os.environ.get("AVATAR_ALSA_MUTE_CARD", "").strip()
# When TTS plays in the browser (not local sd.play), wait this many seconds after the WAV
# duration before listening again — stops the mic from recording speaker output (ASR echo).
BROWSER_TTS_ACOUSTIC_TAIL_S = float(os.environ.get("AVATAR_BROWSER_TTS_ACOUSTIC_TAIL", "0.85"))

# --- VRAM reporting (main) ---
VRAM_GIB_DIVISOR = 1024**3

# --- Subprocess ---
SUBPROCESS_TERMINATE_WAIT_SECONDS = 1

# --- Reading-mode keyword hints (Gemma image path) ---
READING_MODE_KEYWORDS = (
    "read",
    "equation",
    "formula",
    "whiteboard",
    "text",
    "word for word",
    "bottom left",
    "blue text",
    "what does it say",
    "on the board",
    "on the whiteboard",
    "what's on",
    "what is on",
    "read me",
    "read out",
)
