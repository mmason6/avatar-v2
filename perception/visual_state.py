from collections import deque
import threading
import time
import traceback

import constants as C
from perception.camera_capture import capture_frame_blocking

visual_state_buffer = deque(maxlen=C.VISUAL_STATE_BUFFER_MAXLEN)

_visual_loop_error_logged = False


def start_visual_perception(state):
    def loop():
        global _visual_loop_error_logged
        while True:
            try:
                if getattr(state, "foreground_active", False):
                    state.foreground_hold_until = time.time() + C.VISUAL_FOREGROUND_HOLD_EXTENSION_S
                    time.sleep(C.VISUAL_FOREGROUND_POLL_SLEEP_S)
                    continue
                if time.time() < getattr(state, "foreground_hold_until", 0.0):
                    time.sleep(C.VISUAL_FOREGROUND_POLL_SLEEP_S)
                    continue

                image = capture_frame_blocking()
                previous_visual_state = getattr(state, "last_visual_state", "") or ""

                from models.gemma_runner import run_image_with_transcript

                visual_only_prompt = run_image_with_transcript(
                    image,
                    transcript_text="",
                    previous_visual_state=previous_visual_state,
                    identity_memory=state.identity_memory,
                    working_memory=state.memory.get_active_summary(),
                )

                visual_state = ""
                for line in visual_only_prompt.splitlines():
                    if line.strip().startswith("VISUAL_STATE:"):
                        visual_state = line.replace("VISUAL_STATE:", "", 1).strip()
                        break

                if visual_state:
                    visual_state_buffer.append(visual_state)
                    state.last_visual_state = visual_state

                time.sleep(C.VISUAL_STANDBY_LOOP_INTERVAL_S)

            except Exception as e:
                if not _visual_loop_error_logged:
                    print("[visual_state] background loop error:", e)
                    traceback.print_exc()
                    _visual_loop_error_logged = True
                time.sleep(C.VISUAL_STANDBY_LOOP_INTERVAL_S)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
