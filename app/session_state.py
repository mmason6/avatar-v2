import threading

from app.memory_engine import MemoryManager
from perception.attention import AttentionState, SceneIndex


class SessionState:
    def __init__(self):
        self.last_transcript = ""
        self.last_interpreter = ""
        self.last_response_text = ""
        self.last_audio_path = ""
        self.last_image_path = ""
        self.last_visual_state = ""
        self.last_focus_text = ""
        # facts/name used in prompts; episodic storage is MemoryManager
        self.identity_memory = {}
        self.foreground_active = False
        self.foreground_hold_until = 0.0
        self.memory = MemoryManager()
        self.last_memory_update = ""

        # Camera attention (see perception/attention.py); idle timing for wake-orient
        self.attention_state = AttentionState.FOLLOW_HUMAN
        self.last_turn_end_ts = 0.0
        self.last_wake_orient_ts = 0.0
        self.task_focus_deadline_ts = 0.0
        self.scene_index = SceneIndex()

        self.ui_lock = threading.Lock()
        self.turn_seq = 0
        self.last_ui = {}