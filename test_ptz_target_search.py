import unittest
from unittest.mock import patch

from perception.attention import SceneIndex
from perception.target_search_engine import (
    DetectionCandidate,
    TargetSearchConfig,
    TargetSearchEngine,
)
from perception.target_search_service import TargetSearchService


class FakePTZController:
    def __init__(self):
        self.intents = []

    def run_intent(self, intent):
        self.intents.append(intent.value if hasattr(intent, "value") else str(intent))
        return True


class FakeDetector:
    def __init__(self, mapping):
        self.mapping = mapping

    def detect_candidates(self, frames, target_text, *, person_name, viewpoint):
        key = (target_text, viewpoint)
        return list(self.mapping.get(key, []))


def _candidate(
    label: str,
    confidence: float,
    *,
    x: float = 0.5,
    y: float = 0.5,
    w: float = 0.3,
    h: float = 0.3,
    descriptor: str = "",
    identity_confidence: float = 0.0,
):
    return DetectionCandidate(
        label=label,
        confidence=confidence,
        center_x=x,
        center_y=y,
        width=w,
        height=h,
        descriptor=descriptor,
        identity_confidence=identity_confidence,
    )


def _service_with_mapping(mapping, sweep_coords):
    detector = FakeDetector(mapping)
    controller = FakePTZController()
    engine = TargetSearchEngine(
        detector=detector,
        ptz_controller=controller,
        frame_provider=lambda: ["frame"],
        config=TargetSearchConfig(
            sweep_coordinates=sweep_coords,
            max_duration_s=5.0,
            min_confidence=0.55,
            ambiguity_margin=0.12,
            person_id_confidence=0.68,
            person_fallback_confidence=0.45,
            max_reposition_steps=4,
            max_zoom_steps=0,
        ),
        logger=lambda *_args, **_kwargs: None,
    )
    return TargetSearchService(engine=engine)


class TargetSearchServiceTests(unittest.TestCase):
    def test_single_target_found(self):
        svc = _service_with_mapping(
            {
                ("whiteboard", (0, 0)): [
                    _candidate("whiteboard", 0.91, x=0.48, y=0.45, descriptor="left wall")
                ]
            },
            sweep_coords=[(0, 0)],
        )
        out = svc.handle_transcript("look at the whiteboard", identity_memory={})
        self.assertTrue(out.handled)
        self.assertIn("found", out.response_text.lower())
        self.assertIn("whiteboard", out.response_text.lower())

    def test_multi_target_ambiguity(self):
        svc = _service_with_mapping(
            {
                ("whiteboard", (0, 0)): [
                    _candidate("whiteboard", 0.90, x=0.20, descriptor="left wall"),
                    _candidate("whiteboard", 0.88, x=0.80, descriptor="back wall"),
                ]
            },
            sweep_coords=[(0, 0)],
        )
        out = svc.handle_transcript("find the whiteboard", identity_memory={})
        self.assertTrue(out.handled)
        self.assertIn("multiple", out.response_text.lower())
        self.assertIsNotNone(svc.pending)

    def test_target_not_found(self):
        svc = _service_with_mapping({}, sweep_coords=[(0, 0), (1, 0)])
        out = svc.handle_transcript("find the keyboard", identity_memory={})
        self.assertTrue(out.handled)
        self.assertIn("couldn't find", out.response_text.lower())

    def test_duplicate_same_object_does_not_trigger_ambiguity(self):
        svc = _service_with_mapping(
            {
                ("whiteboard", (0, 0)): [
                    _candidate("whiteboard", 0.90, x=0.52, y=0.40, descriptor="back wall whiteboard")
                ],
                ("whiteboard", (1, 0)): [
                    _candidate("whiteboard", 0.89, x=0.60, y=0.43, descriptor="back wall whiteboard")
                ],
            },
            sweep_coords=[(0, 0), (1, 0)],
        )
        out = svc.handle_transcript("look at the whiteboard", identity_memory={})
        self.assertTrue(out.handled)
        self.assertIn("found", out.response_text.lower())
        self.assertNotIn("multiple", out.response_text.lower())

    def test_look_at_me_found_immediately(self):
        svc = _service_with_mapping(
            {
                ("person", (0, 0)): [
                    _candidate(
                        "person",
                        0.89,
                        descriptor="center",
                        identity_confidence=0.82,
                    )
                ]
            },
            sweep_coords=[(0, 0)],
        )
        out = svc.handle_transcript("look at me", identity_memory={"name": "Mal"})
        self.assertTrue(out.handled)
        self.assertIn("found", out.response_text.lower())
        self.assertIn("you", out.response_text.lower())

    def test_look_at_me_found_after_sweep(self):
        svc = _service_with_mapping(
            {
                ("person", (1, 0)): [
                    _candidate(
                        "person",
                        0.90,
                        descriptor="right side",
                        identity_confidence=0.80,
                    )
                ]
            },
            sweep_coords=[(0, 0), (1, 0)],
        )
        out = svc.handle_transcript("find me", identity_memory={"name": "Mal"})
        self.assertTrue(out.handled)
        self.assertIn("found", out.response_text.lower())

    def test_look_at_me_wrong_person_rejected(self):
        svc = _service_with_mapping(
            {
                ("person", (0, 0)): [
                    _candidate(
                        "person",
                        0.88,
                        descriptor="center",
                        identity_confidence=0.50,
                    )
                ]
            },
            sweep_coords=[(0, 0)],
        )
        first = svc.handle_transcript("look at me", identity_memory={"name": "Mal"})
        self.assertTrue(first.handled)
        self.assertIn("is that you", first.response_text.lower())
        self.assertIsNotNone(svc.pending)

        second = svc.handle_transcript("no", identity_memory={"name": "Mal"})
        self.assertTrue(second.handled)
        self.assertIn("couldn't verify", second.response_text.lower())

    def test_scene_index_shortcuts_to_found(self):
        with patch("perception.target_search_engine.C.ATTENTION_SCENE_INDEX_ENABLED", True), patch(
            "perception.attention.C.ATTENTION_SCENE_INDEX_ENABLED", True
        ):
            si = SceneIndex()
            si.add_entry("keyboard", 0, 0, 0.9, "desk", ttl_s=600.0)
            mapping = {
                ("keyboard", (0, 0)): [
                    _candidate("keyboard", 0.91, x=0.5, y=0.5, descriptor="center"),
                ]
            }
            detector = FakeDetector(mapping)
            controller = FakePTZController()
            engine = TargetSearchEngine(
                detector=detector,
                ptz_controller=controller,
                frame_provider=lambda: ["frame"],
                scene_index=si,
                config=TargetSearchConfig(
                    sweep_coordinates=[(1, 0), (2, 0)],
                    max_duration_s=5.0,
                    min_confidence=0.55,
                    max_reposition_steps=4,
                    max_zoom_steps=0,
                    enable_home_normalize=False,
                ),
                logger=lambda *_args, **_kwargs: None,
            )
            svc = TargetSearchService(engine=engine)
            out = svc.handle_transcript("find the keyboard", identity_memory={})
            self.assertTrue(out.handled)
            self.assertEqual(out.search_status, "found")
            self.assertIn("found", out.response_text.lower())


class TargetSearchSweepPlanningTests(unittest.TestCase):
    def test_find_me_waypoints_forward_priority_and_alternation(self):
        engine = TargetSearchEngine(
            detector=FakeDetector({}),
            ptz_controller=FakePTZController(),
            frame_provider=lambda: ["frame"],
            config=TargetSearchConfig(
                yaw_step_deg=30,
                max_abs_yaw_deg=120,
                pitch_tiers_deg=(0, -20, 40, -40),
                alternate_sweep_direction=True,
            ),
            logger=lambda *_args, **_kwargs: None,
        )
        coords = engine._build_find_me_waypoints()
        self.assertEqual(coords[0], (0, 0))

        first_tier = [c for c in coords if c[1] == 0][:5]
        # 30-degree increments in 10-degree units: 0, +3, -3, +6, -6
        self.assertEqual(first_tier, [(0, 0), (3, 0), (-3, 0), (6, 0), (-6, 0)])

        second_tier = [c for c in coords if c[1] == -2][:5]
        self.assertEqual(second_tier, [(0, -2), (-3, -2), (3, -2), (-6, -2), (6, -2)])

    def test_pitch_tiers_convert_to_10_degree_units(self):
        engine = TargetSearchEngine(
            detector=FakeDetector({}),
            ptz_controller=FakePTZController(),
            frame_provider=lambda: ["frame"],
            config=TargetSearchConfig(
                pitch_tiers_deg=(0, -20, 40, -40),
            ),
            logger=lambda *_args, **_kwargs: None,
        )
        self.assertEqual(engine._pitch_tier_units(), [0, -2, 4, -4])

    def test_normalization_hook_runs_before_person_sweep(self):
        engine = TargetSearchEngine(
            detector=FakeDetector({}),
            ptz_controller=FakePTZController(),
            frame_provider=lambda: ["frame"],
            config=TargetSearchConfig(
                max_duration_s=0.01,
                enable_home_normalize=True,
                use_absolute_recenter=True,
                home_zoom_out_steps=1,
                home_yaw_steps=0,
                home_tilt_steps=0,
            ),
            logger=lambda *_args, **_kwargs: None,
        )
        _ = engine.search_target(
            target_text="person",
            person_name="Mal",
            person_mode=True,
        )
        intents = engine.ptz_controller.intents
        self.assertGreaterEqual(len(intents), 3)
        self.assertEqual(intents[0], "stop")
        self.assertEqual(intents[1], "recenter_home")
        self.assertIn("zoom_out", intents[:4])

    def test_normalization_runs_before_non_person_search_too(self):
        engine = TargetSearchEngine(
            detector=FakeDetector({}),
            ptz_controller=FakePTZController(),
            frame_provider=lambda: ["frame"],
            config=TargetSearchConfig(
                max_duration_s=0.01,
                enable_home_normalize=True,
                use_absolute_recenter=True,
                home_zoom_out_steps=1,
            ),
            logger=lambda *_args, **_kwargs: None,
        )
        _ = engine.search_target(
            target_text="whiteboard",
            person_mode=False,
        )
        intents = engine.ptz_controller.intents
        self.assertGreaterEqual(len(intents), 3)
        self.assertEqual(intents[0], "stop")
        self.assertEqual(intents[1], "recenter_home")
        self.assertIn("zoom_out", intents[:4])

    def test_row_major_remains_legacy_compatible(self):
        engine = TargetSearchEngine(
            detector=FakeDetector({}),
            ptz_controller=FakePTZController(),
            frame_provider=lambda: ["frame"],
            config=TargetSearchConfig(
                sweep_side_steps=2,
                yaw_stride_steps=2,
                tilt_levels=(0, 2, -2),
                tilt_stride_steps=2,
                sweep_pattern="row-major",
            ),
            logger=lambda *_args, **_kwargs: None,
        )
        coords = engine._sweep_coordinates()
        self.assertEqual(coords[0], (0, 0))
        self.assertEqual(coords[:3], [(0, 0), (-2, 0), (2, 0)])

    def test_framing_recenters_target_with_multiple_tilt_adjustments(self):
        mapping = {
            ("person", (0, 0)): [
                _candidate("person", 0.92, x=0.5, y=0.10, identity_confidence=0.90)
            ],
            ("person", (0, 1)): [
                _candidate("person", 0.92, x=0.5, y=0.18, identity_confidence=0.90)
            ],
            ("person", (0, 2)): [
                _candidate("person", 0.92, x=0.5, y=0.50, identity_confidence=0.90)
            ],
        }
        controller = FakePTZController()
        engine = TargetSearchEngine(
            detector=FakeDetector(mapping),
            ptz_controller=controller,
            frame_provider=lambda: ["frame"],
            config=TargetSearchConfig(
                sweep_coordinates=[(0, 0)],
                max_duration_s=2.0,
                enable_home_normalize=False,
                max_zoom_steps=0,
            ),
            logger=lambda *_args, **_kwargs: None,
        )
        out = engine.search_target(target_text="person", person_name="Mal", person_mode=True)
        self.assertEqual(out.status, "found")
        tilt_moves = [i for i in controller.intents if i in ("tilt_up_10", "tilt_down_10")]
        self.assertGreaterEqual(len(tilt_moves), 2)


if __name__ == "__main__":
    unittest.main()
