"""
Run OBSBOT camera actions via an external CLI (wraps official OBSBOT SDK or community tools).

Set AVATAR_OBSBOT_CONTROL=1 and AVATAR_OBSBOT_CONTROL_CLI to an executable that accepts
one argument (see _TOKEN_MAP). Example: community https://github.com/mitchelloharawild/obsbot-tiny-2-control
uses `python obsbot.py -ai <mode>` — wrap that in scripts/obsbot_control_example.sh

Official SDK: https://www.obsbot.com/sdk
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time

import constants as C

from perception.obsbot_intent import ObsbotCameraIntent

_warned_no_cli = False
_warned_disabled = False

# Single argv passed to AVATAR_OBSBOT_CONTROL_CLI — your script maps these to SDK calls.
_TOKEN_MAP: dict[ObsbotCameraIntent, str] = {
    ObsbotCameraIntent.TRACK_HUMAN: "normal",
    ObsbotCameraIntent.LOOK_AROUND: "look-around",
    ObsbotCameraIntent.MODE_WHITEBOARD: "whiteboard",
    ObsbotCameraIntent.MODE_DESK: "desk",
    ObsbotCameraIntent.MODE_CLOSEUP: "closeup",
    ObsbotCameraIntent.MODE_UPPERBODY: "upperbody",
    ObsbotCameraIntent.STOP_AI: "stop",
    ObsbotCameraIntent.RECENTER_HOME: "recenter-home",
    ObsbotCameraIntent.LOOK_FOR_SPEAKER: "look-for-speaker",
    ObsbotCameraIntent.PAN_LEFT_10: "pan-left-10",
    ObsbotCameraIntent.PAN_RIGHT_10: "pan-right-10",
    # Hardware mapping note: Tiny2 pitch response is inverted relative to our logical
    # "tilt up/down" intents, so tokens are intentionally swapped here.
    ObsbotCameraIntent.TILT_UP_10: "tilt-down-10",
    ObsbotCameraIntent.TILT_DOWN_10: "tilt-up-10",
    ObsbotCameraIntent.ZOOM_IN: "zoom-in",
    ObsbotCameraIntent.ZOOM_OUT: "zoom-out",
}


def intent_cli_token(intent: ObsbotCameraIntent) -> str:
    return _TOKEN_MAP.get(intent, "none")


def run_obsbot_camera_intent(intent: ObsbotCameraIntent) -> bool:
    """
    Execute camera control. Returns True if a subprocess was started successfully (exit 0).
    """
    global _warned_no_cli, _warned_disabled

    if intent == ObsbotCameraIntent.NONE:
        return False

    if not C.OBSBOT_CONTROL_ENABLED:
        if not _warned_disabled:
            print(
                "[obsbot] Camera control disabled (set AVATAR_OBSBOT_CONTROL=1 and AVATAR_OBSBOT_CONTROL_CLI)."
            )
            _warned_disabled = True
        return False

    cli = C.OBSBOT_CONTROL_CLI
    if not cli:
        if not _warned_no_cli:
            print(
                "[obsbot] AVATAR_OBSBOT_CONTROL_CLI is unset — voice camera commands are ignored. "
                "See scripts/obsbot_control_example.sh and https://www.obsbot.com/sdk"
            )
            _warned_no_cli = True
        return False

    token = intent_cli_token(intent)
    argv = cli.strip().split()
    if not argv:
        return False

    # Resolve executable if first token is a bare name
    exe = argv[0]
    if "/" not in exe and not exe.endswith(".sh"):
        path_exe = shutil.which(exe)
        if path_exe:
            argv[0] = path_exe

    full_cmd = argv + [token]
    print(f'[{time.strftime("%H:%M:%S")}] [obsbot] Running: {" ".join(full_cmd)}')

    try:
        r = subprocess.run(
            full_cmd,
            timeout=C.OBSBOT_CONTROL_TIMEOUT_S,
            check=False,
            env=os.environ.copy(),
        )
        ok = r.returncode == 0
        if not ok:
            print(f"[obsbot] Command exited with {r.returncode}")
        return ok
    except subprocess.TimeoutExpired:
        print("[obsbot] Command timed out")
        return False
    except OSError as e:
        print(f"[obsbot] Failed to run CLI: {e}")
        return False


def settle_after_intent(intent: ObsbotCameraIntent) -> None:
    """Wait for gimbal / AI mode to settle; extra time for look-around sweeps."""
    if intent == ObsbotCameraIntent.NONE:
        return
    time.sleep(C.OBSBOT_SETTLE_S)
    if intent in (
        ObsbotCameraIntent.LOOK_AROUND,
        ObsbotCameraIntent.LOOK_FOR_SPEAKER,
    ):
        time.sleep(C.OBSBOT_LOOK_AROUND_EXTRA_S)
