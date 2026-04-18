import time
import unittest
from unittest.mock import patch

from perception.attention import (
    AttentionState,
    SceneIndex,
    maybe_run_wake_orient,
)
from perception.obsbot_intent import ObsbotCameraIntent, SemanticIntent, semantic_to_direct_intent


class _PausedState:
    attention_state = AttentionState.PAUSED
    scene_index = SceneIndex()
    last_turn_end_ts = time.time() - 500.0
    last_wake_orient_ts = 0.0


class _IdleState:
    attention_state = AttentionState.FOLLOW_HUMAN
    scene_index = SceneIndex()
    last_turn_end_ts = time.time() - 500.0
    last_wake_orient_ts = 0.0


class AttentionWakeOrientTests(unittest.TestCase):
    def test_paused_suppresses_wake_orient(self):
        s = _PausedState()
        prev = s.attention_state
        with patch("perception.attention.C.ATTENTION_ENABLED", True), patch(
            "perception.attention.C.ATTENTION_WAKE_ORIENT_ENABLED", True
        ):
            maybe_run_wake_orient(s, frame_provider=lambda: [])
        self.assertEqual(s.attention_state, prev)

    def test_wake_skipped_before_first_turn_completed(self):
        s = _IdleState()
        s.last_turn_end_ts = 0.0
        with patch("perception.attention.C.ATTENTION_ENABLED", True), patch(
            "perception.attention.C.ATTENTION_WAKE_ORIENT_ENABLED", True
        ):
            maybe_run_wake_orient(s, frame_provider=lambda: [])
        self.assertEqual(s.last_wake_orient_ts, 0.0)


class SceneIndexTests(unittest.TestCase):
    def test_lookup_hit_and_fuzzy(self):
        with patch("perception.attention.C.ATTENTION_SCENE_INDEX_ENABLED", True):
            si = SceneIndex()
            si.add_entry("whiteboard", 2, 0, 0.88, "left wall", ttl_s=600.0)
            e = si.lookup_best("whiteboard")
            self.assertIsNotNone(e)
            self.assertEqual(e.yaw_step, 2)
            e2 = si.lookup_best("the whiteboard")
            self.assertIsNotNone(e2)


class TrackHumanRoutingTests(unittest.TestCase):
    def test_semantic_track_human_maps_to_intent(self):
        si = SemanticIntent(intent_type="camera_direct_move", action="track_human", confidence=0.9)
        self.assertEqual(semantic_to_direct_intent(si), ObsbotCameraIntent.TRACK_HUMAN)


if __name__ == "__main__":
    unittest.main()
