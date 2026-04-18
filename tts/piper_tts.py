import os
import re
import subprocess
import threading
import time
import wave
from dataclasses import dataclass, field

import numpy as np
import sounddevice as sd

import constants as C
from perception.audio_capture import alsa_card_index_from_device, resolve_arecord_device

_pactl_missing_logged = False


def _pulse_source_spec() -> str:
    return C.TTS_PULSE_SOURCE if C.TTS_PULSE_SOURCE else "@DEFAULT_SOURCE@"


def _pactl_set_source_mute(source: str, mute: bool) -> bool:
    try:
        r = subprocess.run(
            ["pactl", "set-source-mute", source, "1" if mute else "0"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _pactl_get_source_volume_text(source: str) -> str | None:
    try:
        r = subprocess.run(
            ["pactl", "get-source-volume", source],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode != 0:
            return None
        return r.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _pactl_set_source_volume_percent(source: str, pct: int) -> bool:
    try:
        r = subprocess.run(
            ["pactl", "set-source-volume", source, f"{pct}%"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _first_percent_in_pactl_volume_dump(dump: str) -> int | None:
    m = re.search(r"(\d+)%", dump)
    return int(m.group(1)) if m else None


def _alsa_mute_card() -> int | None:
    if C.TTS_ALSA_MUTE_CARD.isdigit():
        return int(C.TTS_ALSA_MUTE_CARD)
    return alsa_card_index_from_device(resolve_arecord_device())


def _amixer_set_control_mute_switch(card: int, control: str, mute: bool) -> bool:
    state = "mute" if mute else "unmute"
    try:
        r = subprocess.run(
            ["amixer", "-c", str(card), "-q", "set", control, state],
            capture_output=True,
            timeout=3,
            check=False,
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _amixer_list_simple_control_names(card: int) -> list[str]:
    try:
        r = subprocess.run(
            ["amixer", "-c", str(card), "scontrols"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if r.returncode != 0:
            return []
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    names: list[str] = []
    for line in r.stdout.splitlines():
        m = re.search(r"Simple mixer control '([^']+)'", line)
        if m:
            names.append(m.group(1))
    return names


def _amixer_get_mono_percent(card: int, control: str) -> int | None:
    try:
        r = subprocess.run(
            ["amixer", "-c", str(card), "get", control],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if r.returncode != 0:
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"\[(\d+)%\]", r.stdout)
    return int(m.group(1)) if m else None


def _amixer_set_percent(card: int, control: str, pct: int) -> bool:
    try:
        r = subprocess.run(
            ["amixer", "-c", str(card), "-q", "sset", control, f"{pct}%"],
            capture_output=True,
            timeout=3,
            check=False,
        )
        return r.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _control_name_sounds_like_capture(name: str) -> bool:
    n = name.lower()
    return any(
        k in n
        for k in (
            "mic",
            "capture",
            "pcm",
            "input",
            "adc",
            "line",
            "boost",
            "gain",
        )
    )


@dataclass
class _CaptureMuteToken:
    pulse_mute_applied: bool
    pulse_vol_before_pct: int | None
    alsa_card: int | None
    alsa_switch_control: str | None
    alsa_switch_had_mute: bool
    alsa_volume_restores: list[tuple[str, int]] = field(default_factory=list)


def _apply_capture_mutes() -> _CaptureMuteToken:
    src = _pulse_source_spec()
    tok = _CaptureMuteToken(
        pulse_mute_applied=False,
        pulse_vol_before_pct=None,
        alsa_card=None,
        alsa_switch_control=None,
        alsa_switch_had_mute=False,
        alsa_volume_restores=[],
    )

    vol_dump = _pactl_get_source_volume_text(src)
    if vol_dump is not None:
        before = _first_percent_in_pactl_volume_dump(vol_dump)
        if before is not None and before > 0 and _pactl_set_source_volume_percent(src, 0):
            tok.pulse_vol_before_pct = before
            tok.pulse_mute_applied = True

    if _pactl_set_source_mute(src, True):
        tok.pulse_mute_applied = True

    card = _alsa_mute_card()
    tok.alsa_card = card
    if card is None:
        return tok

    for ctl in ("Capture", "Mic", "PCM Capture", "Digital Mic", "Internal Mic"):
        if _amixer_set_control_mute_switch(card, ctl, True):
            tok.alsa_switch_control = ctl
            tok.alsa_switch_had_mute = True
            break

    seen: set[str] = set()
    for ctl in _amixer_list_simple_control_names(card):
        if ctl in seen:
            continue
        if not _control_name_sounds_like_capture(ctl):
            continue
        seen.add(ctl)
        cur = _amixer_get_mono_percent(card, ctl)
        if cur is None or cur == 0:
            continue
        if _amixer_set_percent(card, ctl, 0):
            tok.alsa_volume_restores.append((ctl, cur))

    return tok


def _release_capture_mutes(tok: _CaptureMuteToken) -> None:
    src = _pulse_source_spec()

    if tok.alsa_card is not None:
        for ctl, orig in tok.alsa_volume_restores:
            _amixer_set_percent(tok.alsa_card, ctl, orig)
        if tok.alsa_switch_had_mute and tok.alsa_switch_control:
            _amixer_set_control_mute_switch(tok.alsa_card, tok.alsa_switch_control, False)

    if tok.pulse_vol_before_pct is not None:
        _pactl_set_source_volume_percent(src, tok.pulse_vol_before_pct)
    _pactl_set_source_mute(src, False)


def _mute_effective(tok: _CaptureMuteToken) -> bool:
    if tok.pulse_mute_applied:
        return True
    if tok.alsa_switch_had_mute:
        return True
    if tok.alsa_volume_restores:
        return True
    return False


def _write_wav_int16(path: str, samples: np.ndarray, sample_rate: int) -> None:
    C.RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(samples.astype(np.int16).tobytes())


def speak_text(text: str, *, play_local: bool = True) -> bool:
    """
    Run Piper, write LAST_TTS_WAV_PATH (for browser lip-sync mirror), optionally play local speakers.

    Returns True if audio was synthesized and written; False if input empty.
    """
    if not text or not text.strip():
        return False

    start = time.time()

    env = os.environ.copy()
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{C.PIPER_LIB_DIR}:{existing}" if existing else C.PIPER_LIB_DIR

    result = subprocess.run(
        [
            C.PIPER_BIN,
            "--model",
            C.PIPER_MODEL,
            "--output_raw",
        ],
        input=text.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        env=env,
    )

    audio_int16 = np.frombuffer(result.stdout, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0

    print(f"[{time.strftime('%H:%M:%S')}] Piper TTS generated in {time.time() - start:.2f}s")

    _write_wav_int16(C.LAST_TTS_WAV_PATH, audio_int16, C.PIPER_SAMPLE_RATE)
    try:
        sz = os.path.getsize(C.LAST_TTS_WAV_PATH)
        print(f"[{time.strftime('%H:%M:%S')}] Piper WAV (lip-sync mirror): {sz} bytes @ {C.PIPER_SAMPLE_RATE} Hz")
    except OSError:
        pass

    global _pactl_missing_logged

    def _playback_local() -> None:
        sd.play(audio_float32, C.PIPER_SAMPLE_RATE)
        sd.wait()

    def _playback_browser_line() -> None:
        print(f"[{time.strftime('%H:%M:%S')}] Piper WAV written for browser: {C.LAST_TTS_WAV_PATH}")

    if not C.TTS_MUTE_MIC:
        if play_local:
            _playback_local()
        else:
            _playback_browser_line()
        return True

    tok = _apply_capture_mutes()
    effective = _mute_effective(tok)
    if not effective and not _pactl_missing_logged:
        print(
            "[tts] AVATAR_TTS_MUTE_MIC is on but capture could not be ducked. "
            "Try: export AVATAR_ALSA_DEVICE=pulse (or pipewire) so capture goes through Pulse, "
            "and/or set AVATAR_ALSA_MUTE_CARD to your mic card index from cat /proc/asound/cards. "
            "Or set AVATAR_TTS_MUTE_MIC=0."
        )
        _pactl_missing_logged = True

    defer_release = (not play_local) and effective

    try:
        if play_local:
            _playback_local()
            time.sleep(C.TTS_POST_PLAY_UNMUTE_DELAY_S)
        else:
            _playback_browser_line()
            if defer_release:
                dur = float(len(audio_float32)) / float(C.PIPER_SAMPLE_RATE) + C.TTS_MUTE_BROWSER_TAIL_S

                def _delayed_release() -> None:
                    time.sleep(dur)
                    _release_capture_mutes(tok)

                threading.Thread(target=_delayed_release, daemon=True).start()
    finally:
        if not defer_release:
            _release_capture_mutes(tok)

    return True
