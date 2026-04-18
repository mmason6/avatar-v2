import unittest

import constants as C
from perception.obsbot_intent import (
    ObsbotCameraIntent,
    classify_camera_route,
    detect_direct_obsbot_intent,
    extract_semantic_camera_intent,
    semantic_to_direct_intent,
)


class ObsbotIntentRouterTests(unittest.TestCase):
    def test_look_up_routes_to_direct(self):
        route, intent = classify_camera_route("Look up.")
        self.assertEqual(route, "camera_direct")
        self.assertEqual(intent, ObsbotCameraIntent.TILT_UP_10)

    def test_zoom_out_routes_to_direct(self):
        route, intent = classify_camera_route("zoom out please")
        self.assertEqual(route, "camera_direct")
        self.assertEqual(intent, ObsbotCameraIntent.ZOOM_OUT)

    def test_recenter_routes_to_direct(self):
        route, intent = classify_camera_route("recenter home")
        self.assertEqual(route, "camera_direct")
        self.assertEqual(intent, ObsbotCameraIntent.RECENTER_HOME)

    def test_direct_has_precedence_over_search(self):
        route, intent = classify_camera_route("look up and look at me")
        self.assertEqual(route, "camera_direct")
        self.assertEqual(intent, ObsbotCameraIntent.TILT_UP_10)

    def test_search_route_when_not_direct(self):
        route, intent = classify_camera_route("look at the whiteboard")
        self.assertEqual(route, "camera_search")
        self.assertEqual(intent, ObsbotCameraIntent.NONE)

    def test_no_speech_never_routes_to_direct(self):
        route, intent = classify_camera_route(C.ASR_NO_SPEECH_SENTINEL)
        self.assertEqual(route, "conversation")
        self.assertEqual(intent, ObsbotCameraIntent.NONE)
        self.assertEqual(detect_direct_obsbot_intent(C.ASR_NO_SPEECH_SENTINEL), ObsbotCameraIntent.NONE)

    def test_semantic_direct_intent_has_confidence_and_action(self):
        semantic = extract_semantic_camera_intent("can you move the camera up a bit", use_model_assist=False)
        self.assertEqual(semantic.intent_type, "camera_direct_move")
        self.assertEqual(semantic.action, "tilt_up")
        self.assertGreaterEqual(semantic.confidence, 0.75)
        self.assertEqual(semantic_to_direct_intent(semantic), ObsbotCameraIntent.TILT_UP_10)

    def test_semantic_search_intent(self):
        semantic = extract_semantic_camera_intent("find the whiteboard", use_model_assist=False)
        self.assertEqual(semantic.intent_type, "camera_search_target")
        self.assertEqual(semantic.target_text, "whiteboard")
        self.assertGreaterEqual(semantic.confidence, 0.45)


if __name__ == "__main__":
    unittest.main()
