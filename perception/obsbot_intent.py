"""
Map user speech (ASR) to OBSBOT camera actions.

Pair with perception/obsbot_control.py and AVATAR_OBSBOT_CONTROL_CLI — see constants.
Official SDK: https://www.obsbot.com/sdk
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
import re

import constants as C


class ObsbotCameraIntent(str, Enum):
    """CLI token is obsbot_control._intent_cli_token(intent)."""

    NONE = "none"
    TRACK_HUMAN = "track_human"
    LOOK_AROUND = "look_around"
    MODE_WHITEBOARD = "whiteboard"
    MODE_DESK = "desk"
    MODE_CLOSEUP = "closeup"
    MODE_UPPERBODY = "upperbody"
    STOP_AI = "stop"
    RECENTER_HOME = "recenter_home"
    LOOK_FOR_SPEAKER = "look_for_speaker"
    PAN_LEFT_10 = "pan_left_10"
    PAN_RIGHT_10 = "pan_right_10"
    TILT_UP_10 = "tilt_up_10"
    TILT_DOWN_10 = "tilt_down_10"
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"


@dataclass
class SemanticIntent:
    intent_type: str = "conversation"
    action: str = ""
    target_text: str = ""
    confidence: float = 0.0
    needs_clarification: bool = False
    clarification_question: str = ""


_DIRECT_ACTION_TO_INTENT: dict[str, ObsbotCameraIntent] = {
    "pan_left": ObsbotCameraIntent.PAN_LEFT_10,
    "pan_right": ObsbotCameraIntent.PAN_RIGHT_10,
    "tilt_up": ObsbotCameraIntent.TILT_UP_10,
    "tilt_down": ObsbotCameraIntent.TILT_DOWN_10,
    "zoom_in": ObsbotCameraIntent.ZOOM_IN,
    "zoom_out": ObsbotCameraIntent.ZOOM_OUT,
    "stop": ObsbotCameraIntent.STOP_AI,
    "recenter": ObsbotCameraIntent.RECENTER_HOME,
    "look_around": ObsbotCameraIntent.LOOK_AROUND,
    "look_for_speaker": ObsbotCameraIntent.LOOK_FOR_SPEAKER,
    "track_human": ObsbotCameraIntent.TRACK_HUMAN,
}


def _normalize_for_match(transcript: str | None) -> str:
    if not transcript:
        return ""
    t = str(transcript).lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(t.split())


def _clamp_conf(v: float) -> float:
    try:
        n = float(v)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, n))


def _semantic_from_payload(payload: dict) -> SemanticIntent:
    si = SemanticIntent(
        intent_type=str(payload.get("intent_type", "conversation")).strip().lower(),
        action=str(payload.get("action", "")).strip().lower(),
        target_text=str(payload.get("target_text", "")).strip(),
        confidence=_clamp_conf(payload.get("confidence", 0.0)),
        needs_clarification=bool(payload.get("needs_clarification", False)),
        clarification_question=str(payload.get("clarification_question", "")).strip(),
    )
    if si.intent_type not in {"camera_direct_move", "camera_search_target", "conversation", "unknown"}:
        si.intent_type = "unknown"
    if si.intent_type == "unknown":
        si.intent_type = "conversation"
    return si


def detect_direct_obsbot_intent(transcript: str | None) -> ObsbotCameraIntent:
    """
    Direct, deterministic camera commands that should consume a turn.
    """
    if not transcript or not str(transcript).strip():
        return ObsbotCameraIntent.NONE
    if transcript.strip() == C.ASR_NO_SPEECH_SENTINEL:
        return ObsbotCameraIntent.NONE

    t = _normalize_for_match(transcript)
    if not t:
        return ObsbotCameraIntent.NONE

    if any(p in t for p in ("recenter home", "re centre home", "recenter", "re centre", "center camera", "centre camera")):
        return ObsbotCameraIntent.RECENTER_HOME

    if any(
        p in t
        for p in (
            "look around for the speaker",
            "look around for the person",
            "look around for who",
            "look for the speaker",
            "look for the person speaking",
            "find the speaker",
            "find who is speaking",
            "find who s speaking",
            "search for the speaker",
            "scan for the speaker",
            "where is the speaker",
            "look for who s talking",
        )
    ):
        return ObsbotCameraIntent.LOOK_FOR_SPEAKER

    if any(
        p in t
        for p in (
            "look around",
            "look round",
            "pan around",
            "scan the room",
            "sweep the room",
            "look left and right",
            "turn all the way around",
        )
    ):
        return ObsbotCameraIntent.LOOK_AROUND

    # Resume person tracking — exclude "look at me" (handled by camera_search / look_at_me).
    if any(
        p in t
        for p in (
            "focus on me",
            "follow me again",
            "track me again",
            "track me",
            "follow me",
            "back to me",
            "human tracking",
            "normal tracking",
            "default tracking",
            "back to normal view",
            "back to the person",
        )
    ):
        return ObsbotCameraIntent.TRACK_HUMAN

    if "zoom in" in t:
        return ObsbotCameraIntent.ZOOM_IN
    if "zoom out" in t:
        return ObsbotCameraIntent.ZOOM_OUT

    if any(
        p in t
        for p in (
            "stop tracking",
            "stop moving",
            "static camera",
            "hold still",
            "freeze the camera",
            "stop camera",
            "stop",
        )
    ):
        return ObsbotCameraIntent.STOP_AI

    if any(p in t for p in ("look left", "pan left", "nudge left", "turn left", "rotate left")) or re.search(
        r"\bmove(?:\s+the)?\s+camera\s+left\b", t
    ):
        return ObsbotCameraIntent.PAN_LEFT_10
    if any(p in t for p in ("look right", "pan right", "nudge right", "turn right", "rotate right")) or re.search(
        r"\bmove(?:\s+the)?\s+camera\s+right\b", t
    ):
        return ObsbotCameraIntent.PAN_RIGHT_10

    if any(p in t for p in ("look up", "tilt up", "nudge up", "pitch up", "angle up")) or re.search(
        r"\bmove(?:\s+the)?\s+camera\s+up\b", t
    ):
        return ObsbotCameraIntent.TILT_UP_10
    if any(p in t for p in ("look down", "tilt down", "nudge down", "pitch down", "angle down")) or re.search(
        r"\bmove(?:\s+the)?\s+camera\s+down\b", t
    ):
        return ObsbotCameraIntent.TILT_DOWN_10

    return ObsbotCameraIntent.NONE


def _fallback_semantic_intent(transcript: str | None) -> SemanticIntent:
    direct = detect_direct_obsbot_intent(transcript)
    if direct != ObsbotCameraIntent.NONE:
        action = next((a for a, i in _DIRECT_ACTION_TO_INTENT.items() if i == direct), "")
        return SemanticIntent(
            intent_type="camera_direct_move",
            action=action,
            confidence=0.86,
        )

    from perception.target_search_intent import parse_search_intent

    parsed = parse_search_intent(transcript)
    if parsed.intent_type in ("look_at_me", "find_target"):
        target = parsed.target_text if parsed.target_text else ("me" if parsed.intent_type == "look_at_me" else "")
        return SemanticIntent(
            intent_type="camera_search_target",
            target_text=target,
            confidence=0.78,
        )
    return SemanticIntent(intent_type="conversation", confidence=0.2)


def _extract_semantic_intent_via_model(transcript: str, recent_context: str = "") -> SemanticIntent | None:
    try:
        from models.gemma_runner import run_semantic_intent_extraction
    except Exception:
        return None
    try:
        raw = run_semantic_intent_extraction(transcript=transcript, recent_context=recent_context)
    except Exception:
        return None
    if not raw:
        return None
    if isinstance(raw, dict):
        return _semantic_from_payload(raw)
    text = str(raw).strip()
    payload = None
    try:
        payload = json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                payload = json.loads(m.group(0))
            except Exception:
                payload = None
    if not isinstance(payload, dict):
        return None
    return _semantic_from_payload(payload)


def extract_semantic_camera_intent(
    transcript: str | None,
    *,
    recent_context: str = "",
    use_model_assist: bool = True,
) -> SemanticIntent:
    if not transcript or not str(transcript).strip():
        return SemanticIntent(intent_type="conversation", confidence=0.0)
    if transcript.strip() == C.ASR_NO_SPEECH_SENTINEL:
        return SemanticIntent(intent_type="conversation", confidence=0.0)

    if use_model_assist and C.INTENT_USE_MODEL_ASSIST:
        model_semantic = _extract_semantic_intent_via_model(str(transcript), recent_context=recent_context)
        if model_semantic is not None:
            fallback = _fallback_semantic_intent(transcript)
            # Safety: if model says conversation but fallback found clear direct command,
            # trust deterministic parser.
            if (
                model_semantic.intent_type == "conversation"
                and fallback.intent_type == "camera_direct_move"
                and fallback.confidence >= 0.80
            ):
                return fallback
            return model_semantic

    return _fallback_semantic_intent(transcript)


def semantic_to_direct_intent(semantic: SemanticIntent) -> ObsbotCameraIntent:
    if semantic.intent_type != "camera_direct_move":
        return ObsbotCameraIntent.NONE
    return _DIRECT_ACTION_TO_INTENT.get(semantic.action, ObsbotCameraIntent.NONE)


def classify_camera_route(transcript: str | None) -> tuple[str, ObsbotCameraIntent]:
    """
    Returns (route, direct_intent), where route is one of:
      camera_direct | camera_search | conversation
    """
    semantic = extract_semantic_camera_intent(transcript, use_model_assist=False)
    direct_intent = semantic_to_direct_intent(semantic)
    if direct_intent != ObsbotCameraIntent.NONE:
        return "camera_direct", direct_intent

    if semantic.intent_type == "camera_search_target":
        return "camera_search", ObsbotCameraIntent.NONE

    return "conversation", ObsbotCameraIntent.NONE


def detect_obsbot_intent(transcript: str | None) -> ObsbotCameraIntent:
    if not transcript or not str(transcript).strip():
        return ObsbotCameraIntent.NONE
    if transcript.strip() == C.ASR_NO_SPEECH_SENTINEL:
        return ObsbotCameraIntent.NONE

    direct = detect_direct_obsbot_intent(transcript)
    if direct != ObsbotCameraIntent.NONE:
        return direct

    t = " ".join(str(transcript).lower().split())

    # Speaker search — before "look around" / pan phrases
    if any(
        p in t
        for p in (
            "look around for the speaker",
            "look around for the person",
            "look around for who",
            "look for the speaker",
            "look for the person speaking",
            "find the speaker",
            "find who's speaking",
            "find who is speaking",
            "search for the speaker",
            "scan for the speaker",
            "where is the speaker",
            "look for who's talking",
        )
    ):
        return ObsbotCameraIntent.LOOK_FOR_SPEAKER

    # Room sweep — before "look left" / "look right" so "look left and right" maps here
    if any(
        p in t
        for p in (
            "look around",
            "look round",
            "pan around",
            "scan the room",
            "sweep the room",
            "look left and right",
            "turn all the way around",
        )
    ):
        return ObsbotCameraIntent.LOOK_AROUND

    # Zoom (SDK normalized 1.0–2.0; CLI applies x2 / ÷2)
    if "zoom in" in t:
        return ObsbotCameraIntent.ZOOM_IN
    if "zoom out" in t:
        return ObsbotCameraIntent.ZOOM_OUT

    # Re-center tracking before pan/tilt phrases that could overlap ("look at me", …)
    if any(
        p in t
        for p in (
            "focus on me",
            "follow me again",
            "track me again",
            "track me",
            "follow me",
            "back to me",
            "look at me",
            "human tracking",
            "normal tracking",
            "default tracking",
            "back to normal view",
            "back to the person",
        )
    ):
        return ObsbotCameraIntent.TRACK_HUMAN

    if "whiteboard" in t and any(
        k in t for k in ("focus", "point", "look at", "show", "turn to", "film", "frame")
    ):
        return ObsbotCameraIntent.MODE_WHITEBOARD
    if "desk" in t and any(k in t for k in ("focus", "look at", "show", "point")):
        return ObsbotCameraIntent.MODE_DESK

    # ±10° relative moves (hold position — AI stays off until "track me" / modes)
    if (
        "pan left" in t
        or "nudge left" in t
        or "look left by" in t
        or "look left 10" in t
        or "turn left 10" in t
        or "rotate left" in t
        or (
            "look left" in t
            and "10" in t
            and ("degree" in t or "degrees" in t)
            and "look left and right" not in t
        )
        or ("look left" in t and "look left and right" not in t)
    ):
        return ObsbotCameraIntent.PAN_LEFT_10
    if (
        "pan right" in t
        or "nudge right" in t
        or "look right by" in t
        or "look right 10" in t
        or "turn right 10" in t
        or "rotate right" in t
        or (
            "look right" in t
            and "10" in t
            and ("degree" in t or "degrees" in t)
        )
        or "look right" in t
    ):
        return ObsbotCameraIntent.PAN_RIGHT_10

    if (
        "tilt up" in t
        or "nudge up" in t
        or "look up by" in t
        or "look up 10" in t
        or "pitch up" in t
        or "angle up 10" in t
        or (
            "look up" in t
            and "10" in t
            and ("degree" in t or "degrees" in t)
        )
    ):
        return ObsbotCameraIntent.TILT_UP_10
    if (
        "tilt down" in t
        or "nudge down" in t
        or "look down by" in t
        or "look down 10" in t
        or "pitch down" in t
        or "angle down 10" in t
        or (
            "look down" in t
            and "10" in t
            and ("degree" in t or "degrees" in t)
        )
    ):
        return ObsbotCameraIntent.TILT_DOWN_10

    if any(p in t for p in ("whiteboard mode", "white board mode", "show the whiteboard")):
        return ObsbotCameraIntent.MODE_WHITEBOARD
    if any(p in t for p in ("desk mode", "show my desk", "look at the desk")):
        return ObsbotCameraIntent.MODE_DESK
    if any(p in t for p in ("close up", "close-up", "closeup")):
        return ObsbotCameraIntent.MODE_CLOSEUP
    if "upper body" in t or "upperbody" in t:
        return ObsbotCameraIntent.MODE_UPPERBODY

    if any(
        p in t
        for p in (
            "stop tracking",
            "stop moving",
            "static camera",
            "hold still",
            "freeze the camera",
        )
    ):
        return ObsbotCameraIntent.STOP_AI

    return ObsbotCameraIntent.NONE
