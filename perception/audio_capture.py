import os
import pathlib
import re
import subprocess
import time
import numpy as np
import soundfile as sf

import constants as C

_logged_capture_device = False


def alsa_card_index_from_device(device: str) -> int | None:
    """If ``device`` is plughw:N,M or hw:N,M, return card index N for amixer -c."""
    d = device.strip()
    for pat in (r"plughw:(\d+),\d+", r"hw:(\d+),\d+"):
        m = re.match(pat, d)
        if m:
            return int(m.group(1))
    return None


def _alsa_plughw_for_same_usb_device_as_v4l(camera_index: int) -> str | None:
    """
    If video{N} and an ALSA card are interfaces of the same USB composite device, their sysfs
    interface paths share the same parent directory (the USB device folder). Return plughw:C,0.
    """
    v4l_iface = pathlib.Path(f"/sys/class/video4linux/video{camera_index}/device")
    if not v4l_iface.exists():
        return None
    try:
        v4l_resolved = v4l_iface.resolve()
    except OSError:
        return None
    usb_parent = v4l_resolved.parent

    sound_root = pathlib.Path("/sys/class/sound")
    if not sound_root.is_dir():
        return None

    matching: list[int] = []
    for card in sorted(sound_root.glob("card*")):
        suffix = card.name[4:]
        if not suffix.isdigit():
            continue
        snd_iface = card / "device"
        if not snd_iface.exists():
            continue
        try:
            snd_resolved = snd_iface.resolve()
        except OSError:
            continue
        if snd_resolved.parent == usb_parent:
            matching.append(int(suffix))

    if not matching:
        return None
    card_num = min(matching)
    return f"plughw:{card_num},0"


def resolve_arecord_device(camera_index: int | None = None) -> str:
    """
    Choose ALSA device for arecord: explicit env, then USB match to camera, else 'default'.
    """
    global _logged_capture_device

    explicit = os.environ.get("AVATAR_ALSA_DEVICE", "").strip()
    if explicit:
        resolved = explicit
        reason = "AVATAR_ALSA_DEVICE"
    else:
        follow = os.environ.get("AVATAR_AUDIO_FOLLOW_CAMERA", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        idx = C.CAMERA_INDEX if camera_index is None else camera_index
        if follow:
            matched = _alsa_plughw_for_same_usb_device_as_v4l(idx)
            if matched:
                resolved = matched
                reason = f"USB match for video device index {idx} (AVATAR_CAMERA_INDEX)"
            else:
                resolved = "default"
                reason = (
                    f"no sysfs ALSA sibling for video{idx}; set AVATAR_ALSA_DEVICE or check cabling"
                )
        else:
            resolved = "default"
            reason = "AVATAR_AUDIO_FOLLOW_CAMERA=0"

    if not _logged_capture_device:
        print(f'[audio] capture ALSA device: "{resolved}" ({reason})')
        _logged_capture_device = True

    return resolved


def record_wav_until_silence(
    output_path: str,
    samplerate: int = C.AUDIO_SAMPLE_RATE,
    channels: int = C.AUDIO_CHANNELS,
    threshold: float = C.AUDIO_SILENCE_THRESHOLD,
    silence_seconds: float = C.AUDIO_SILENCE_END_SECONDS,
    max_seconds: float = C.AUDIO_MAX_RECORD_SECONDS,
    device: str | None = None,
    camera_index: int | None = None,
):
    """
    Record from the microphone until silence. If ``device`` is None, resolves via
    ``resolve_arecord_device(camera_index)`` so the OBSBOT (or any UVC+USB-audio composite)
    can use the mic on the same gadget as ``/dev/video{camera_index}``.
    """
    dev = device if device is not None else resolve_arecord_device(camera_index)

    chunk_frames = C.AUDIO_CHUNK_FRAMES
    bytes_per_sample = C.AUDIO_BYTES_PER_SAMPLE
    chunk_bytes = chunk_frames * channels * bytes_per_sample

    frames = []
    speech_started = False
    speech_start_time = None
    silence_start = None
    start_time = time.time()
    last_print = 0.0

    process = subprocess.Popen(
        [
            "arecord",
            "-D",
            dev,
            "-f",
            "S16_LE",
            "-r",
            str(samplerate),
            "-c",
            str(channels),
            "-t",
            "raw",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )

    try:
        while True:
            raw = process.stdout.read(chunk_bytes)
            if not raw:
                break

            chunk = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            level = float(np.max(np.abs(chunk)))
            now = time.time()

            if C.AUDIO_LEVELS_IN_TERMINAL and now - last_print > C.AUDIO_LEVEL_PRINT_INTERVAL_SECONDS:
                phase = "speech" if speech_started else "waiting"
                print(f"[audio] in={level:.4f} peak  ({phase})")
                last_print = now

            if not speech_started:
                if level > threshold:
                    speech_started = True
                    speech_start_time = now
                    silence_start = None
                    frames.append(chunk.copy())
                    print("Speech detected. Recording...")
                else:
                    if (now - start_time) >= max_seconds:
                        raise RuntimeError("No speech detected before timeout.")
                    continue
            else:
                frames.append(chunk.copy())

                if level > threshold:
                    silence_start = None
                else:
                    if silence_start is None:
                        silence_start = now

                if silence_start is not None and (now - silence_start) >= silence_seconds:
                    break

                if (now - speech_start_time) >= max_seconds:
                    break

    finally:
        process.terminate()
        try:
            process.wait(timeout=C.SUBPROCESS_TERMINATE_WAIT_SECONDS)
        except Exception:
            process.kill()

    if not frames:
        raise RuntimeError("No usable speech recorded.")

    audio_np = np.concatenate(frames, axis=0)
    sf.write(output_path, audio_np, samplerate)
