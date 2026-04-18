import cv2
import threading
import time
from PIL import Image
from collections import deque

import constants as C

_recent_frames = deque(maxlen=C.CAMERA_RECENT_FRAMES_BUFFER_MAXLEN)
_latest_frame = None
_frame_lock = threading.Lock()
_camera_thread_started = False


def start_camera_loop(camera_index: int = C.CAMERA_INDEX, width: int = C.CAMERA_FRAME_WIDTH, height: int = C.CAMERA_FRAME_HEIGHT):
    global _camera_thread_started

    if _camera_thread_started:
        return

    _camera_thread_started = True

    def loop():
        global _latest_frame

        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Reduce stale frames (motion blur on hands); ignored on some backends.
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if not cap.isOpened():
            raise RuntimeError("Could not open camera")

        aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[camera] requested {width}x{height}, device reports {aw}x{ah}")

        try:
            while True:
                ok, frame = cap.read()
                if ok:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    ts = time.time()

                    with _frame_lock:
                        _latest_frame = frame_rgb
                        _recent_frames.append((ts, frame_rgb.copy()))
        finally:
            cap.release()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()


def wait_for_first_frame(timeout_s: float | None = None) -> None:
    """Block until the camera thread has stored at least one frame, or raise on timeout."""
    if timeout_s is None:
        timeout_s = C.CAMERA_FIRST_FRAME_TIMEOUT_S
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with _frame_lock:
            if _latest_frame is not None:
                return
        time.sleep(C.CAMERA_FIRST_FRAME_POLL_S)
    raise RuntimeError(
        f"Camera produced no frame within {timeout_s}s. Check device index and permissions."
    )


def capture_frame():
    with _frame_lock:
        if _latest_frame is None:
            raise RuntimeError("No camera frame available yet")
        frame_copy = _latest_frame.copy()

    return Image.fromarray(frame_copy)


def capture_frame_blocking(timeout_s: float | None = None):
    """Return a PIL image, polling until a frame exists or timeout (for async camera warmup)."""
    if timeout_s is None:
        timeout_s = C.CAMERA_CAPTURE_BLOCK_TIMEOUT_S
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with _frame_lock:
            if _latest_frame is not None:
                return Image.fromarray(_latest_frame.copy())
        time.sleep(C.CAMERA_FIRST_FRAME_POLL_S)
    raise RuntimeError(
        f"No camera frame available within {timeout_s}s."
    )

def get_latest_preview_jpeg(quality: int = 82) -> bytes | None:
    """Encode the latest RGB frame as JPEG for the web UI preview, or None if unavailable."""
    with _frame_lock:
        if _latest_frame is None:
            return None
        bgr = cv2.cvtColor(_latest_frame.copy(), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buf.tobytes()


def get_recent_frames(seconds: float = C.CAMERA_RECENT_SECONDS, max_frames: int = C.CAMERA_RECENT_MAX_FRAMES):
    cutoff = time.time() - seconds

    with _frame_lock:
        selected = [(ts, f.copy()) for ts, f in _recent_frames if ts >= cutoff]

    if not selected:
        return []

    if len(selected) > max_frames:
        step = len(selected) / max_frames
        reduced = []
        for i in range(max_frames):
            idx = int(i * step)
            if idx >= len(selected):
                idx = len(selected) - 1
            reduced.append(selected[idx])
        selected = reduced

    return [Image.fromarray(f) for _, f in selected]
