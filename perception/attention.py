"""
Camera attention state machine: wake-orient, follow-human default, task focus, paused.

Mapping: each PAN_LEFT_10 / PAN_RIGHT_10 is one 10° logical step (see obsbot_control).
Wake micro-scan absolute waypoints: center(0) → −30° → +30° → center(0):
  3× pan left, 6× pan right, 3× pan left from the pose after zoom/recenter.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable

import constants as C

if TYPE_CHECKING:
    pass


class AttentionState(str, Enum):
    FOLLOW_HUMAN = "follow_human"
    WAKE_ORIENT = "wake_orient"
    TASK_FOCUS = "task_focus"
    PAUSED = "paused"


def log_attention_event(event: str, **kwargs: Any) -> None:
    payload = {"event": event, "ts": round(time.time(), 3), **kwargs}
    print("[attention] " + json.dumps(payload, ensure_ascii=True))


def _normalize_label(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


@dataclass
class SceneIndexEntry:
    label_norm: str
    yaw_step: int
    tilt_step: int
    confidence: float
    descriptor: str
    ts: float
    ttl_s: float


class SceneIndex:
    """Lightweight label → last-known PTZ pose for search acceleration."""

    def __init__(self, default_ttl_s: float | None = None):
        self._by_label: dict[str, SceneIndexEntry] = {}
        self._default_ttl_s = float(default_ttl_s if default_ttl_s is not None else C.ATTENTION_SCENE_INDEX_TTL_S)

    def expire_old(self, now: float | None = None) -> None:
        now = now if now is not None else time.time()
        dead = [k for k, e in self._by_label.items() if now > e.ts + e.ttl_s]
        for k in dead:
            del self._by_label[k]

    def add_entry(
        self,
        label: str,
        yaw_step: int,
        tilt_step: int,
        confidence: float,
        descriptor: str,
        *,
        ts: float | None = None,
        ttl_s: float | None = None,
    ) -> None:
        if not C.ATTENTION_SCENE_INDEX_ENABLED:
            return
        key = _normalize_label(label)
        if not key:
            return
        ts = ts if ts is not None else time.time()
        ttl = float(ttl_s if ttl_s is not None else self._default_ttl_s)
        ent = SceneIndexEntry(
            label_norm=key,
            yaw_step=int(yaw_step),
            tilt_step=int(tilt_step),
            confidence=float(confidence),
            descriptor=(descriptor or "").strip(),
            ts=ts,
            ttl_s=ttl,
        )
        prev = self._by_label.get(key)
        if prev is None or ent.confidence >= prev.confidence:
            self._by_label[key] = ent
            log_attention_event("scene_index_add", label=key, yaw=yaw_step, tilt=tilt_step, conf=round(confidence, 3))

    def lookup_best(self, target_text: str, now: float | None = None) -> SceneIndexEntry | None:
        if not C.ATTENTION_SCENE_INDEX_ENABLED:
            return None
        self.expire_old(now)
        key = _normalize_label(target_text)
        if not key:
            return None
        if key in self._by_label:
            e = self._by_label[key]
            log_attention_event("scene_index_hit", label=key, yaw=e.yaw_step, tilt=e.tilt_step)
            return e
        # Substring match: user says "the whiteboard" vs stored "whiteboard"
        for label, e in self._by_label.items():
            if label in key or key in label:
                log_attention_event("scene_index_hit_fuzzy", query=key, matched=label, yaw=e.yaw_step, tilt=e.tilt_step)
                return e
        log_attention_event("scene_index_miss", query=key)
        return None


def transition(state, new: AttentionState, reason: str) -> None:
    old = getattr(state, "attention_state", AttentionState.FOLLOW_HUMAN)
    if old == new:
        return
    state.attention_state = new
    log_attention_event("state_transition", from_state=old.value, to_state=new.value, reason=reason)


def apply_attention_for_direct_intent(state, intent) -> None:
    """Update attention state after a resolved camera_direct OBSBOT intent."""
    if not C.ATTENTION_ENABLED:
        return
    from perception.obsbot_intent import ObsbotCameraIntent

    if intent == ObsbotCameraIntent.STOP_AI:
        transition(state, AttentionState.PAUSED, "stop_ai_intent")
        return
    if intent == ObsbotCameraIntent.TRACK_HUMAN:
        transition(state, AttentionState.FOLLOW_HUMAN, "track_human_intent")
        state.task_focus_deadline_ts = 0.0
        log_attention_event("return_to_follow_human", reason="track_human_command")
        return


def on_camera_search_finished(state, *, success: bool) -> None:
    """After camera_search route completes (found / ambiguous / not found)."""
    if not C.ATTENTION_ENABLED:
        return
    if success:
        transition(state, AttentionState.TASK_FOCUS, "camera_search_framed_target")
        state.task_focus_deadline_ts = time.time() + C.ATTENTION_TASK_FOCUS_TIMEOUT_S
        log_attention_event(
            "task_focus_deadline_set",
            deadline_ts=round(state.task_focus_deadline_ts, 3),
            timeout_s=C.ATTENTION_TASK_FOCUS_TIMEOUT_S,
        )
    else:
        # Stay in current mode; optional: remain FOLLOW if search failed
        if getattr(state, "attention_state", None) == AttentionState.WAKE_ORIENT:
            return
        transition(state, AttentionState.FOLLOW_HUMAN, "camera_search_no_framed_target")


def maybe_auto_return_from_task_focus(state, transcript_for_joint: str | None) -> None:
    """
    Auto-return to FOLLOW_HUMAN when task focus deadline expires or user says done / track me.
    Heuristic: simple keyword checks on transcript (topic-shift is non-goal for this pass).
    """
    if not C.ATTENTION_ENABLED:
        return
    if getattr(state, "attention_state", None) != AttentionState.TASK_FOCUS:
        return

    t = _normalize_label(transcript_for_joint or "")
    if t:
        done_phrases = (
            "that's enough",
            "that is enough",
            "you can stop",
            "back to me",
            "look at me",
            "follow me",
            "track me",
            "focus on me",
            "human tracking",
            "default tracking",
            "done with that",
            "okay done",
        )
        if any(p in t for p in done_phrases):
            _resume_follow_human(state, "user_explicit_resume_phrase")
            return

    deadline = float(getattr(state, "task_focus_deadline_ts", 0.0) or 0.0)
    if deadline > 0 and time.time() >= deadline:
        _resume_follow_human(state, "task_focus_timeout")


def _resume_follow_human(state, reason: str) -> None:
    from perception.obsbot_control import run_obsbot_camera_intent, settle_after_intent
    from perception.obsbot_intent import ObsbotCameraIntent

    state.task_focus_deadline_ts = 0.0
    transition(state, AttentionState.FOLLOW_HUMAN, reason)
    log_attention_event("return_to_follow_human", reason=reason)
    if C.OBSBOT_CONTROL_ENABLED and C.OBSBOT_CONTROL_CLI:
        if run_obsbot_camera_intent(ObsbotCameraIntent.TRACK_HUMAN):
            settle_after_intent(ObsbotCameraIntent.TRACK_HUMAN)


def maybe_run_wake_orient(
    state,
    *,
    frame_provider: Callable[[], list],
) -> None:
    """
    Wide-angle micro-scan after long idle: zoom out + recenter, then 0 → −30° → +30° → 0, then track human.
    Suppressed when PAUSED or when cooldown/idle gates fail.
    """
    if not C.ATTENTION_ENABLED or not C.ATTENTION_WAKE_ORIENT_ENABLED:
        return
    if getattr(state, "attention_state", None) == AttentionState.PAUSED:
        log_attention_event("wake_orient_skipped", reason="paused")
        return

    now = time.time()
    last_end = float(getattr(state, "last_turn_end_ts", 0.0) or 0.0)
    if last_end <= 0:
        return
    idle_s = now - last_end
    if idle_s < C.ATTENTION_IDLE_THRESHOLD_S:
        return

    last_wake = float(getattr(state, "last_wake_orient_ts", 0.0) or 0.0)
    if last_wake > 0 and (now - last_wake) < C.ATTENTION_WAKE_ORIENT_COOLDOWN_S:
        log_attention_event("wake_orient_skipped", reason="cooldown", idle_s=round(idle_s, 2))
        return

    from perception.obsbot_control import run_obsbot_camera_intent, settle_after_intent
    from perception.obsbot_intent import ObsbotCameraIntent

    transition(state, AttentionState.WAKE_ORIENT, "idle_wake_micro_scan")
    log_attention_event(
        "wake_orient_start",
        mapping="10deg_per_pan_step; sequence center->L30->R30->center => pan_left×3, pan_right×6, pan_left×3",
    )

    if not (C.OBSBOT_CONTROL_ENABLED and C.OBSBOT_CONTROL_CLI):
        log_attention_event("wake_orient_skipped", reason="obsbot_disabled")
        transition(state, AttentionState.FOLLOW_HUMAN, "wake_no_hardware")
        return

    def settle(intent) -> None:
        if run_obsbot_camera_intent(intent):
            settle_after_intent(intent)

    # Normalize like PTZ search: stop AI, recenter, zoom out
    settle(ObsbotCameraIntent.STOP_AI)
    settle(ObsbotCameraIntent.RECENTER_HOME)
    for _ in range(max(0, C.PTZ_SEARCH_HOME_ZOOM_OUT_STEPS)):
        settle(ObsbotCameraIntent.ZOOM_OUT)

    # Absolute semantics from center: 3× pan_left (−30°) → 6× pan_right (+30° from −30) → 3× pan_left (center).
    legs = (
        ("to_left_30", ObsbotCameraIntent.PAN_LEFT_10, 3),
        ("to_right_30", ObsbotCameraIntent.PAN_RIGHT_10, 6),
        ("to_center", ObsbotCameraIntent.PAN_LEFT_10, 3),
    )
    step_i = 0
    for leg_name, intent, count in legs:
        for _ in range(count):
            step_i += 1
            ok = run_obsbot_camera_intent(intent)
            if ok:
                settle_after_intent(intent)
            log_attention_event(
                "wake_orient_step",
                leg=leg_name,
                step=step_i,
                intent=intent.value,
                ok=ok,
            )
        if C.ATTENTION_SCENE_INDEX_ENABLED and state.scene_index is not None:
            _ingest_scene_anchors_at_pose(state, frame_provider, leg=leg_name)

    # End wake-orient: resume human tracking
    settle(ObsbotCameraIntent.TRACK_HUMAN)
    state.last_wake_orient_ts = time.time()
    transition(state, AttentionState.FOLLOW_HUMAN, "wake_orient_complete")
    log_attention_event("wake_orient_complete", last_wake_orient_ts=state.last_wake_orient_ts)


def _ingest_scene_anchors_at_pose(state, frame_provider: Callable[[], list], *, leg: str) -> None:
    """Best-effort anchor detection at current pose (bounded calls)."""
    try:
        from models.gemma_runner import run_open_vocab_target_detection
    except Exception as exc:
        log_attention_event("scene_ingest_skip", reason=f"import:{exc}")
        return

    si: SceneIndex = state.scene_index
    if si is None:
        return
    anchors = list(C.ATTENTION_SCENE_ANCHORS)[: C.ATTENTION_SCENE_INDEX_MAX_ANCHORS_PER_WAYPOINT]
    frames = frame_provider()
    if not frames:
        return
    # Logical pose after legs — engine uses incremental steps; wake scan does not track yaw in state.
    # Store yaw_step=0 as unknown for wake-only ingest; search sweep uses real coords.
    yaw_guess = 0
    tilt_guess = 0
    for anchor in anchors:
        try:
            raw = run_open_vocab_target_detection(frames, target_text=anchor, person_name=None)
        except Exception:
            continue
        for item in raw or []:
            try:
                conf = float(item.get("confidence", 0.0))
                if conf < C.PTZ_SEARCH_MIN_CONFIDENCE:
                    continue
                si.add_entry(
                    anchor,
                    yaw_guess,
                    tilt_guess,
                    conf,
                    str(item.get("descriptor", "")).strip(),
                    ttl_s=C.ATTENTION_SCENE_INDEX_TTL_S,
                )
            except (TypeError, ValueError):
                continue
    log_attention_event("scene_ingest_waypoint", leg=leg, anchors_tried=len(anchors))


def ingest_detection_candidates_for_scene_index(
    scene_index: SceneIndex | None,
    target_text: str,
    viewpoint: tuple[int, int],
    candidates: list,
) -> None:
    if not C.ATTENTION_SCENE_INDEX_ENABLED or scene_index is None:
        return
    yaw, tilt = int(viewpoint[0]), int(viewpoint[1])
    for c in candidates:
        try:
            scene_index.add_entry(
                c.label,
                yaw,
                tilt,
                float(c.confidence),
                getattr(c, "descriptor", "") or "",
                ttl_s=C.ATTENTION_SCENE_INDEX_TTL_S,
            )
        except Exception:
            continue
