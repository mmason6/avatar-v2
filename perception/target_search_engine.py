from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol
import json
import math
import time

import constants as C
from perception.attention import ingest_detection_candidates_for_scene_index
from perception.obsbot_control import run_obsbot_camera_intent
from perception.obsbot_intent import ObsbotCameraIntent


@dataclass
class DetectionCandidate:
    label: str
    confidence: float
    center_x: float
    center_y: float
    width: float
    height: float
    descriptor: str
    identity_confidence: float = 0.0
    score: float = 0.0
    yaw_step: int = 0
    tilt_step: int = 0

    @property
    def area(self) -> float:
        return max(0.0, min(1.0, self.width * self.height))


@dataclass
class SearchResult:
    status: str
    target_text: str
    reason: str = ""
    best_candidate: DetectionCandidate | None = None
    candidates: list[DetectionCandidate] = field(default_factory=list)
    clarification_options: list[str] = field(default_factory=list)
    used_person_fallback: bool = False


@dataclass
class TargetSearchConfig:
    min_confidence: float = C.PTZ_SEARCH_MIN_CONFIDENCE
    ambiguity_margin: float = C.PTZ_SEARCH_AMBIGUITY_MARGIN
    max_duration_s: float = C.PTZ_SEARCH_MAX_DURATION_S
    sweep_side_steps: int = C.PTZ_SEARCH_SWEEP_SIDE_STEPS
    yaw_stride_steps: int = C.PTZ_SEARCH_YAW_STRIDE_STEPS
    tilt_levels: tuple[int, ...] = C.PTZ_SEARCH_TILT_LEVELS
    tilt_stride_steps: int = C.PTZ_SEARCH_TILT_STRIDE_STEPS
    sweep_pattern: str = C.PTZ_SEARCH_SWEEP_PATTERN
    max_reposition_steps: int = C.PTZ_SEARCH_MAX_REPOSITION_STEPS
    step_settle_s: float = C.PTZ_SEARCH_STEP_SETTLE_S
    min_target_area: float = C.PTZ_SEARCH_MIN_TARGET_AREA
    max_target_area: float = C.PTZ_SEARCH_MAX_TARGET_AREA
    max_zoom_steps: int = C.PTZ_SEARCH_MAX_ZOOM_STEPS
    person_id_confidence: float = C.PTZ_SEARCH_PERSON_ID_CONFIDENCE
    person_fallback_confidence: float = C.PTZ_SEARCH_PERSON_FALLBACK_CONFIDENCE
    enable_home_normalize: bool = C.PTZ_SEARCH_ENABLE_HOME_NORMALIZE
    home_yaw_steps: int = C.PTZ_SEARCH_HOME_YAW_STEPS
    home_tilt_steps: int = C.PTZ_SEARCH_HOME_TILT_STEPS
    home_zoom_out_steps: int = C.PTZ_SEARCH_HOME_ZOOM_OUT_STEPS
    use_absolute_recenter: bool = C.PTZ_SEARCH_USE_ABSOLUTE_RECENTER
    yaw_step_deg: int = C.PTZ_SEARCH_YAW_STEP_DEG
    max_abs_yaw_deg: int = C.PTZ_SEARCH_MAX_ABS_YAW_DEG
    pitch_tiers_deg: tuple[int, ...] = C.PTZ_SEARCH_PITCH_TIERS_DEG
    alternate_sweep_direction: bool = C.PTZ_SEARCH_ALTERNATE_SWEEP_DIRECTION
    sweep_coordinates: list[tuple[int, int]] | None = None


class OpenVocabularyDetector(Protocol):
    def detect_candidates(
        self,
        frames,
        target_text: str,
        *,
        person_name: str | None,
        viewpoint: tuple[int, int],
    ) -> list[DetectionCandidate]:
        ...


class DefaultGemmaDetector:
    def detect_candidates(
        self,
        frames,
        target_text: str,
        *,
        person_name: str | None,
        viewpoint: tuple[int, int],
    ) -> list[DetectionCandidate]:
        from models.gemma_runner import run_open_vocab_target_detection

        raw_candidates = run_open_vocab_target_detection(
            frames,
            target_text=target_text,
            person_name=person_name,
        )
        out: list[DetectionCandidate] = []
        for item in raw_candidates:
            out.append(
                DetectionCandidate(
                    label=str(item.get("label", target_text)),
                    confidence=float(item.get("confidence", 0.0)),
                    center_x=float(item.get("center_x", 0.5)),
                    center_y=float(item.get("center_y", 0.5)),
                    width=float(item.get("width", 0.25)),
                    height=float(item.get("height", 0.25)),
                    descriptor=str(item.get("descriptor", "")).strip(),
                    identity_confidence=float(item.get("identity_confidence", 0.0)),
                )
            )
        return out


class PTZController:
    def __init__(self, settle_s: float):
        self._settle_s = max(0.0, settle_s)

    def run_intent(self, intent: ObsbotCameraIntent) -> bool:
        ok = run_obsbot_camera_intent(intent)
        if ok and self._settle_s > 0.0:
            time.sleep(self._settle_s)
        return ok


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


class TargetSearchEngine:
    def __init__(
        self,
        *,
        detector: OpenVocabularyDetector | None = None,
        ptz_controller: PTZController | None = None,
        frame_provider: Callable[[], list] | None = None,
        config: TargetSearchConfig | None = None,
        logger: Callable[[str], None] | None = None,
        scene_index=None,
    ):
        self.detector = detector or DefaultGemmaDetector()
        self.ptz_controller = ptz_controller or PTZController(settle_s=C.PTZ_SEARCH_STEP_SETTLE_S)
        self.frame_provider = frame_provider
        self.config = config or TargetSearchConfig()
        self.logger = logger or print
        self.scene_index = scene_index

    def _log(self, event: str, **kwargs) -> None:
        payload = {"event": event, **kwargs, "ts": round(time.time(), 3)}
        self.logger("[ptz-search] " + json.dumps(payload, ensure_ascii=True))

    def _current_frames(self) -> list:
        if self.frame_provider is None:
            from perception.camera_capture import capture_frame, get_recent_frames

            recent = get_recent_frames()
            if recent:
                return recent
            return [capture_frame()]
        return self.frame_provider()

    def _score_candidate(
        self,
        candidate: DetectionCandidate,
        *,
        prefer_descriptor: str | None,
        person_mode: bool,
    ) -> float:
        center_dist = math.hypot(candidate.center_x - 0.5, candidate.center_y - 0.5)
        base = candidate.confidence + (candidate.area * 0.18) - (center_dist * 0.25)
        if person_mode:
            base += candidate.identity_confidence * 0.35
        if prefer_descriptor:
            low = candidate.descriptor.lower()
            if prefer_descriptor.lower() in low:
                base += 0.20
        return base

    @staticmethod
    def _dedupe_preserve_order(values: list[int]) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for v in values:
            if v in seen:
                continue
            seen.add(v)
            out.append(v)
        return out

    def _yaw_step_units(self) -> int:
        return max(1, int(round(float(self.config.yaw_step_deg) / 10.0)))

    def _max_abs_yaw_units(self) -> int:
        return max(0, int(round(float(self.config.max_abs_yaw_deg) / 10.0)))

    def _pitch_tier_units(self) -> list[int]:
        raw = self.config.pitch_tiers_deg or (0,)
        converted = [int(round(float(v) / 10.0)) for v in raw]
        if 0 not in converted:
            converted.insert(0, 0)
        return self._dedupe_preserve_order(converted)

    def _build_forward_priority_yaw_order(self, max_abs_yaw_units: int, step_units: int) -> list[int]:
        step = max(1, int(step_units))
        max_abs = max(0, int(max_abs_yaw_units))
        order = [0]
        offset = step
        while offset <= max_abs:
            order.append(offset)
            order.append(-offset)
            offset += step
        return order

    def _reverse_forward_priority_yaw_order(self, order: list[int]) -> list[int]:
        # Keep 0 first; reverse left/right preference per ring.
        reversed_order = [0]
        i = 1
        while i + 1 < len(order):
            reversed_order.extend([order[i + 1], order[i]])
            i += 2
        if i < len(order):
            reversed_order.append(order[i])
        return reversed_order

    def _normalize_pose_for_search(self, current_pose: tuple[int, int]) -> tuple[int, int]:
        if not self.config.enable_home_normalize:
            return current_pose

        self.ptz_controller.run_intent(ObsbotCameraIntent.STOP_AI)
        if self.config.use_absolute_recenter:
            self.ptz_controller.run_intent(ObsbotCameraIntent.RECENTER_HOME)
            # recenter-home enforces true neutral; restart logical tracking from origin
            current_pose = (0, 0)
        zoom_out_steps = max(0, int(self.config.home_zoom_out_steps))
        for _ in range(zoom_out_steps):
            self.ptz_controller.run_intent(ObsbotCameraIntent.ZOOM_OUT)

        home = (int(self.config.home_yaw_steps), int(self.config.home_tilt_steps))
        normalized = self._move_with_limit(
            current_pose,
            home,
            step_limit=max(0, self.config.max_reposition_steps * 2),
        )
        self._log(
            "home_normalize",
            enabled=True,
            home=list(home),
            zoom_out_steps=zoom_out_steps,
            resulting_pose=list(normalized),
        )
        return normalized

    def _build_find_me_waypoints(self) -> list[tuple[int, int]]:
        yaw_step_units = self._yaw_step_units()
        max_abs_yaw_units = self._max_abs_yaw_units()
        pitch_units = self._pitch_tier_units()
        base_yaw = self._build_forward_priority_yaw_order(max_abs_yaw_units, yaw_step_units)

        coords: list[tuple[int, int]] = []
        for idx, pitch in enumerate(pitch_units):
            yaw_order = list(base_yaw)
            if self.config.alternate_sweep_direction and (idx % 2 == 1):
                yaw_order = self._reverse_forward_priority_yaw_order(yaw_order)
            for yaw in yaw_order:
                coords.append((int(yaw), int(pitch)))

        # De-duplicate and force (0,0) first for deterministic startup check.
        deduped: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for coord in coords:
            if coord in seen:
                continue
            seen.add(coord)
            deduped.append(coord)
        if (0, 0) not in deduped:
            deduped.insert(0, (0, 0))
        elif deduped[0] != (0, 0):
            deduped = [(0, 0)] + [c for c in deduped if c != (0, 0)]
        return deduped

    def _refine_person_candidate(
        self,
        *,
        base_candidate: DetectionCandidate,
        current_pose: tuple[int, int],
        target_text: str,
        person_name: str | None,
        prefer_descriptor: str | None,
    ) -> tuple[DetectionCandidate, tuple[int, int]]:
        # Bounded local probe around first plausible candidate for early exit.
        probe_offsets = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
        best = base_candidate
        best_pose = current_pose

        for off_yaw, off_tilt in probe_offsets:
            probe = (current_pose[0] + off_yaw, current_pose[1] + off_tilt)
            pose = self._move_with_limit(current_pose, probe, step_limit=3)
            frames = self._current_frames()
            found = self.detector.detect_candidates(
                frames,
                target_text=target_text,
                person_name=person_name,
                viewpoint=probe,
            )
            for c in found:
                c.center_x = _clamp01(c.center_x)
                c.center_y = _clamp01(c.center_y)
                c.width = _clamp01(c.width)
                c.height = _clamp01(c.height)
                c.yaw_step = probe[0]
                c.tilt_step = probe[1]
                c.score = self._score_candidate(c, prefer_descriptor=prefer_descriptor, person_mode=True)
                if c.score > best.score:
                    best = c
                    best_pose = pose
            current_pose = pose

        self._log(
            "person_refine",
            best_confidence=round(best.confidence, 3),
            best_identity_confidence=round(best.identity_confidence, 3),
            best_pose=[best.yaw_step, best.tilt_step],
        )
        return best, best_pose

    def _sweep_coordinates(self) -> list[tuple[int, int]]:
        if self.config.sweep_coordinates:
            return list(self.config.sweep_coordinates)

        side = max(0, self.config.sweep_side_steps)
        yaw_stride = max(1, int(self.config.yaw_stride_steps))
        tilt_stride = max(1, int(self.config.tilt_stride_steps))
        pattern = (self.config.sweep_pattern or "interleaved").strip().lower()
        if pattern not in {"row-major", "interleaved"}:
            pattern = "interleaved"

        yaws = list(range(-side, side + 1, yaw_stride))
        if 0 not in yaws:
            yaws.append(0)
            yaws.sort()

        raw_levels = self.config.tilt_levels if self.config.tilt_levels else (0,)
        levels: list[int] = []
        for lvl in raw_levels:
            i_lvl = int(lvl)
            if i_lvl == 0:
                levels.append(0)
                continue
            # Keep levels that align with requested vertical stride (10-degree units).
            if abs(i_lvl) % tilt_stride == 0:
                levels.append(i_lvl)
        if not levels:
            levels = [0]
        elif 0 not in levels:
            levels.insert(0, 0)

        positives = sorted({l for l in levels if l > 0})
        negatives = sorted({l for l in levels if l < 0})
        tilt_priority = [0] + positives + negatives

        coords: list[tuple[int, int]] = []

        if pattern == "row-major":
            row_levels = list(levels)
            for i, tilt in enumerate(row_levels):
                row_yaws = list(yaws)
                if i % 2 == 1:
                    row_yaws.reverse()
                for yaw in row_yaws:
                    coords.append((int(yaw), int(tilt)))
        else:
            # Center-first yaw order improves acquisition for "look at me".
            yaws_sorted = sorted(set(int(y) for y in yaws))
            yaw_order: list[int] = []
            if 0 in yaws_sorted:
                yaw_order.append(0)
            step = yaw_stride
            while step <= side:
                if step in yaws_sorted:
                    yaw_order.append(step)
                if -step in yaws_sorted:
                    yaw_order.append(-step)
                step += yaw_stride
            for y in yaws_sorted:
                if y not in yaw_order:
                    yaw_order.append(y)

            for yaw in yaw_order:
                for tilt in tilt_priority:
                    coords.append((int(yaw), int(tilt)))

        # De-duplicate while preserving order.
        deduped: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for coord in coords:
            if coord in seen:
                continue
            seen.add(coord)
            deduped.append(coord)
        coords = deduped

        if (0, 0) not in coords:
            coords.insert(0, (0, 0))
        elif coords[0] != (0, 0):
            coords = [(0, 0)] + [c for c in coords if c != (0, 0)]
        return coords

    def _move_step_toward(self, axis: str, direction: int) -> bool:
        if axis == "yaw":
            intent = ObsbotCameraIntent.PAN_RIGHT_10 if direction > 0 else ObsbotCameraIntent.PAN_LEFT_10
        else:
            # These intents are logical; obsbot_control maps them to hardware tokens
            # where Tiny2 pitch behavior is inverted.
            intent = ObsbotCameraIntent.TILT_UP_10 if direction > 0 else ObsbotCameraIntent.TILT_DOWN_10
        ok = self.ptz_controller.run_intent(intent)
        self._log("move_step", axis=axis, direction=direction, intent=intent.value, ok=ok)
        return ok

    def _move_to_coordinate(self, current: tuple[int, int], target: tuple[int, int]) -> tuple[int, int]:
        cur_yaw, cur_tilt = current
        tgt_yaw, tgt_tilt = target

        # Yaw first, then tilt for predictable sweep path.
        while cur_yaw != tgt_yaw:
            direction = 1 if tgt_yaw > cur_yaw else -1
            if not self._move_step_toward("yaw", direction):
                break
            cur_yaw += direction

        while cur_tilt != tgt_tilt:
            direction = 1 if tgt_tilt > cur_tilt else -1
            if not self._move_step_toward("tilt", direction):
                break
            cur_tilt += direction

        return cur_yaw, cur_tilt

    def _move_with_limit(self, current: tuple[int, int], target: tuple[int, int], step_limit: int) -> tuple[int, int]:
        cur_yaw, cur_tilt = current
        tgt_yaw, tgt_tilt = target
        remaining = max(0, step_limit)
        while cur_yaw != tgt_yaw and remaining > 0:
            direction = 1 if tgt_yaw > cur_yaw else -1
            if not self._move_step_toward("yaw", direction):
                break
            cur_yaw += direction
            remaining -= 1
        while cur_tilt != tgt_tilt and remaining > 0:
            direction = 1 if tgt_tilt > cur_tilt else -1
            if not self._move_step_toward("tilt", direction):
                break
            cur_tilt += direction
            remaining -= 1
        return cur_yaw, cur_tilt

    def _dedupe_candidates(self, candidates: list[DetectionCandidate]) -> list[DetectionCandidate]:
        # Sort best-first so first kept candidate is the strongest representative.
        ordered = sorted(candidates, key=lambda x: x.score, reverse=True)
        kept: list[DetectionCandidate] = []

        # Track seen semantic descriptors to avoid "same whiteboard, many waypoints"
        # being treated as multiple targets.
        seen_descriptor_keys: set[tuple[str, str]] = set()

        for c in ordered:
            desc_key = (c.label.strip().lower(), c.descriptor.strip().lower())
            if desc_key[1] and desc_key in seen_descriptor_keys:
                continue

            duplicate = False
            for k in kept:
                same_label = k.label.strip().lower() == c.label.strip().lower()
                close_center = abs(k.center_x - c.center_x) < 0.18 and abs(k.center_y - c.center_y) < 0.18
                # Cross-waypoint suppression: if label and center are very close, treat as same object.
                if same_label and close_center:
                    duplicate = True
                    break
            if duplicate:
                continue

            kept.append(c)
            if desc_key[1]:
                seen_descriptor_keys.add(desc_key)
        return kept

    def _candidate_location_phrase(self, c: DetectionCandidate) -> str:
        if c.center_x < 0.35:
            horizontal = "left"
        elif c.center_x > 0.65:
            horizontal = "right"
        else:
            horizontal = "center"

        if c.center_y < 0.35:
            vertical = "upper"
        elif c.center_y > 0.70:
            vertical = "lower"
        else:
            vertical = "middle"
        label = c.descriptor.strip() or f"{horizontal} {vertical}"
        return f"{label} ({horizontal}/{vertical})"

    def _should_ambiguous(self, ranked: list[DetectionCandidate]) -> bool:
        if len(ranked) < 2:
            return False
        if ranked[1].score + self.config.ambiguity_margin >= ranked[0].score:
            return True
        top_two_strong = ranked[0].confidence >= self.config.min_confidence and ranked[1].confidence >= self.config.min_confidence
        return top_two_strong

    def _apply_framing(
        self,
        candidate: DetectionCandidate,
        current_pose: tuple[int, int],
        *,
        target_text: str | None = None,
        person_name: str | None = None,
    ) -> tuple[int, int]:
        target_pose = (candidate.yaw_step, candidate.tilt_step)
        pose = self._move_with_limit(current_pose, target_pose, self.config.max_reposition_steps)

        # Iterative center-lock: detect-adjust-detect cycles so we center targets
        # reliably instead of using a single nudge.
        center_tolerance = 0.08
        max_center_iters = 5
        current = candidate

        for _ in range(max_center_iters):
            x_offset = current.center_x - 0.5
            y_offset = current.center_y - 0.5
            if abs(x_offset) <= center_tolerance and abs(y_offset) <= center_tolerance:
                break

            moved = False
            if abs(x_offset) > center_tolerance:
                yaw_dir = 1 if x_offset > 0 else -1
                if self._move_step_toward("yaw", yaw_dir):
                    pose = (pose[0] + yaw_dir, pose[1])
                    moved = True

            if abs(y_offset) > center_tolerance:
                # If target is high in frame (negative offset), move camera logically "up"
                # which maps to physical down on this hardware via token inversion.
                tilt_dir = -1 if y_offset > 0 else 1
                if self._move_step_toward("tilt", tilt_dir):
                    pose = (pose[0], pose[1] + tilt_dir)
                    moved = True

            if not moved:
                break

            refreshed = self.detector.detect_candidates(
                self._current_frames(),
                target_text=target_text or current.label,
                person_name=person_name,
                viewpoint=pose,
            )
            if refreshed:
                updated = refreshed[0]
                updated.center_x = _clamp01(updated.center_x)
                updated.center_y = _clamp01(updated.center_y)
                updated.width = _clamp01(updated.width)
                updated.height = _clamp01(updated.height)
                updated.yaw_step = pose[0]
                updated.tilt_step = pose[1]
                current = updated

        # Zoom policy after centering pass.
        for _ in range(self.config.max_zoom_steps):
            area = current.area
            if area < self.config.min_target_area:
                self.ptz_controller.run_intent(ObsbotCameraIntent.ZOOM_IN)
                continue
            if area > self.config.max_target_area:
                self.ptz_controller.run_intent(ObsbotCameraIntent.ZOOM_OUT)
            break

        self._log(
            "framed_candidate",
            label=current.label,
            confidence=round(current.confidence, 3),
            identity_confidence=round(current.identity_confidence, 3),
            pose=list(pose),
            descriptor=current.descriptor,
            center=[round(current.center_x, 3), round(current.center_y, 3)],
        )
        return pose

    def _try_scene_index_hint(
        self,
        *,
        current_pose: tuple[int, int],
        target_text: str,
        person_name: str | None,
        person_mode: bool,
        prefer_descriptor: str | None,
        started: float,
    ) -> tuple[SearchResult | None, bool]:
        """
        Returns (result, attempted_hint).
        attempted_hint is True if we moved to a stored pose; caller must reset logical pose to home if result is None.
        """
        if person_mode or self.scene_index is None or not C.ATTENTION_SCENE_INDEX_ENABLED:
            return None, False
        hint = self.scene_index.lookup_best(target_text)
        if hint is None:
            return None, False
        self._log("scene_index_hint_try", target=target_text, pose=[hint.yaw_step, hint.tilt_step])
        pose = self._move_to_coordinate(current_pose, (hint.yaw_step, hint.tilt_step))
        if time.time() - started > self.config.max_duration_s:
            self._normalize_pose_for_search((0, 0))
            return None, True
        frames = self._current_frames()
        found = self.detector.detect_candidates(
            frames,
            target_text=target_text,
            person_name=person_name,
            viewpoint=(hint.yaw_step, hint.tilt_step),
        )
        for c in found:
            c.center_x = _clamp01(c.center_x)
            c.center_y = _clamp01(c.center_y)
            c.width = _clamp01(c.width)
            c.height = _clamp01(c.height)
            c.yaw_step = hint.yaw_step
            c.tilt_step = hint.tilt_step
            c.score = self._score_candidate(c, prefer_descriptor=prefer_descriptor, person_mode=person_mode)
        plausible = [c for c in found if c.confidence >= self.config.min_confidence]
        if not plausible:
            self._log("scene_index_hint_failed", target=target_text)
            self._normalize_pose_for_search((0, 0))
            return None, True
        ranked = sorted(plausible, key=lambda x: x.score, reverse=True)
        if self._should_ambiguous(ranked):
            options = [self._candidate_location_phrase(c) for c in ranked[:4]]
            self._log("search_ambiguous", target=target_text, options=options, source="scene_index")
            return (
                SearchResult(
                    status="ambiguous",
                    target_text=target_text,
                    reason="Multiple plausible matches (scene index).",
                    candidates=ranked[:4],
                    clarification_options=options,
                ),
                True,
            )
        best = ranked[0]
        pose = self._apply_framing(
            best,
            pose,
            target_text=target_text,
            person_name=person_name if person_mode else None,
        )
        self._log(
            "search_found",
            target=target_text,
            confidence=round(best.confidence, 3),
            identity_confidence=round(best.identity_confidence, 3),
            descriptor=best.descriptor,
            source="scene_index",
        )
        return (
            SearchResult(
                status="found",
                target_text=target_text,
                best_candidate=best,
                candidates=ranked[:4],
                reason="Target framed via scene index hint.",
            ),
            True,
        )

    def search_target(
        self,
        *,
        target_text: str,
        person_name: str | None = None,
        person_mode: bool = False,
        prefer_descriptor: str | None = None,
    ) -> SearchResult:
        started = time.time()
        self._log(
            "search_start",
            target=target_text,
            person_mode=person_mode,
            person_name=person_name or "",
            prefer_descriptor=prefer_descriptor or "",
        )

        current_pose = (0, 0)
        # For deterministic behavior, always normalize before any target search.
        current_pose = self._normalize_pose_for_search(current_pose)
        hint_result, hint_attempted = self._try_scene_index_hint(
            current_pose=current_pose,
            target_text=target_text,
            person_name=person_name,
            person_mode=person_mode,
            prefer_descriptor=prefer_descriptor,
            started=started,
        )
        if hint_result is not None:
            return hint_result
        if hint_attempted:
            current_pose = (0, 0)

        if person_mode:
            if self.config.sweep_coordinates:
                coords = self._sweep_coordinates()
            else:
                coords = self._build_find_me_waypoints()
        else:
            coords = self._sweep_coordinates()
        all_candidates: list[DetectionCandidate] = []

        for idx, coord in enumerate(coords):
            elapsed = time.time() - started
            if elapsed > self.config.max_duration_s:
                self._log("search_timeout", target=target_text, elapsed=round(elapsed, 2), visited=idx)
                break

            current_pose = self._move_to_coordinate(current_pose, coord)
            frames = self._current_frames()
            found = self.detector.detect_candidates(
                frames,
                target_text=target_text,
                person_name=person_name,
                viewpoint=coord,
            )
            self._log("detector_result", viewpoint=list(coord), count=len(found), target=target_text)
            for c in found:
                c.center_x = _clamp01(c.center_x)
                c.center_y = _clamp01(c.center_y)
                c.width = _clamp01(c.width)
                c.height = _clamp01(c.height)
                c.yaw_step = coord[0]
                c.tilt_step = coord[1]
                c.score = self._score_candidate(c, prefer_descriptor=prefer_descriptor, person_mode=person_mode)
                all_candidates.append(c)

            ingest_detection_candidates_for_scene_index(self.scene_index, target_text, coord, found)

            if person_mode and found:
                local = sorted(found, key=lambda x: x.score, reverse=True)[0]
                local, current_pose = self._refine_person_candidate(
                    base_candidate=local,
                    current_pose=current_pose,
                    target_text=target_text,
                    person_name=person_name,
                    prefer_descriptor=prefer_descriptor,
                )
                confident_identity = bool(person_name) and (
                    local.confidence >= self.config.min_confidence
                    and local.identity_confidence >= self.config.person_id_confidence
                )
                confident_person = (not person_name) and local.confidence >= self.config.min_confidence
                if confident_identity or confident_person:
                    current_pose = self._apply_framing(
                        local,
                        current_pose,
                        target_text=target_text,
                        person_name=person_name,
                    )
                    self._log("person_early_exit", target=target_text, pose=[local.yaw_step, local.tilt_step])
                    return SearchResult(
                        status="found",
                        target_text=target_text,
                        best_candidate=local,
                        candidates=[local],
                        reason="Person found during local refinement.",
                    )

        plausible = [c for c in all_candidates if c.confidence >= self.config.min_confidence]
        plausible = self._dedupe_candidates(plausible)
        ranked = sorted(plausible, key=lambda x: x.score, reverse=True)

        if not ranked:
            self._log("search_not_found", target=target_text)
            return SearchResult(
                status="not_found",
                target_text=target_text,
                reason=f"No confident match for '{target_text}'",
            )

        if person_mode and person_name:
            id_ranked = [c for c in ranked if c.identity_confidence >= self.config.person_id_confidence]
            if id_ranked:
                ranked = id_ranked
            else:
                fallback = [c for c in ranked if c.identity_confidence >= self.config.person_fallback_confidence]
                if fallback:
                    best = fallback[0]
                    current_pose = self._apply_framing(
                        best,
                        current_pose,
                        target_text=target_text,
                        person_name=person_name,
                    )
                    return SearchResult(
                        status="needs_confirmation",
                        target_text=target_text,
                        reason="identity_low_confidence",
                        best_candidate=best,
                        candidates=ranked[:4],
                        used_person_fallback=True,
                    )
                self._log("person_not_found", target=target_text)
                return SearchResult(
                    status="not_found",
                    target_text=target_text,
                    reason="No confident person identity match.",
                    candidates=ranked[:4],
                )

        if self._should_ambiguous(ranked):
            options = [self._candidate_location_phrase(c) for c in ranked[:4]]
            self._log("search_ambiguous", target=target_text, options=options)
            return SearchResult(
                status="ambiguous",
                target_text=target_text,
                reason="Multiple plausible matches.",
                candidates=ranked[:4],
                clarification_options=options,
            )

        best = ranked[0]
        current_pose = self._apply_framing(
            best,
            current_pose,
            target_text=target_text,
            person_name=person_name if person_mode else None,
        )
        self._log(
            "search_found",
            target=target_text,
            confidence=round(best.confidence, 3),
            identity_confidence=round(best.identity_confidence, 3),
            descriptor=best.descriptor,
        )
        return SearchResult(
            status="found",
            target_text=target_text,
            best_candidate=best,
            candidates=ranked[:4],
            reason="Target framed successfully.",
        )
