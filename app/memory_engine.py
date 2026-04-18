from __future__ import annotations

from dataclasses import dataclass, field
from typing import List
import time

import constants as C


@dataclass
class MemoryArtifact:
    content: str
    context_tag: str = C.MEMORY_DEFAULT_CONTEXT
    importance: float = 1.0
    reinforcement: float = 1.0
    last_seen: float = field(default_factory=time.time)
    active: bool = False

    @property
    def score(self) -> float:
        return self.importance + self.reinforcement


class MemoryManager:
    def __init__(self, log_path: str = C.MEMORY_TRACE_FILENAME):
        self.artifacts: List[MemoryArtifact] = []
        self.current_context: str = C.MEMORY_DEFAULT_CONTEXT
        self.log_path = log_path

    def log(self, message: str) -> None:
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")

    def set_context(self, context_tag: str) -> None:
        self.current_context = context_tag.strip() or C.MEMORY_DEFAULT_CONTEXT
        self.log(f"CONTEXT -> {self.current_context}")

    def add_artifact(
        self,
        content: str,
        context_tag: str | None = None,
        importance: float = 1.0,
        reinforcement: float = 1.0,
    ) -> None:
        content = content.strip()
        if not content:
            return

        tag = context_tag or self.current_context
        now = time.time()

        for artifact in self.artifacts:
            if artifact.content.lower() == content.lower() and artifact.context_tag == tag:
                artifact.reinforcement += reinforcement
                artifact.importance = max(artifact.importance, importance)
                artifact.last_seen = now
                self.log(
                    f"REINFORCE -> content={artifact.content!r} | "
                    f"context={artifact.context_tag} | "
                    f"importance={artifact.importance:.2f} | "
                    f"reinforcement={artifact.reinforcement:.2f}"
                )
                return

        artifact = MemoryArtifact(
            content=content,
            context_tag=tag,
            importance=importance,
            reinforcement=reinforcement,
            last_seen=now,
        )
        self.artifacts.append(artifact)
        self.log(
            f"ADD -> content={artifact.content!r} | "
            f"context={artifact.context_tag} | "
            f"importance={artifact.importance:.2f} | "
            f"reinforcement={artifact.reinforcement:.2f}"
        )

    def get_active_memory(self, max_items: int = C.MEMORY_MAX_ACTIVE_ITEMS) -> List[MemoryArtifact]:
        def _aligned(tag: str) -> bool:
            if self.current_context == C.MEMORY_DEFAULT_CONTEXT:
                return True
            return tag == self.current_context

        ranked = sorted(
            self.artifacts,
            key=lambda a: (_aligned(a.context_tag), a.score, a.last_seen),
            reverse=True,
        )

        active = ranked[:max_items]

        active_ids = {id(a) for a in active}
        for artifact in self.artifacts:
            artifact.active = id(artifact) in active_ids

        self.log(
            "ACTIVE -> " +
            "; ".join(f"{a.content!r} [{a.context_tag}] score={a.score:.2f}" for a in active)
            if active else "ACTIVE -> none"
        )

        return active

    def get_active_summary(self, max_items: int = C.MEMORY_MAX_ACTIVE_ITEMS) -> str:
        active = self.get_active_memory(max_items=max_items)
        if not active:
            return C.EMPTY_WORKING_MEMORY
        return "\n".join(f"- {a.content}" for a in active)

    def decay(self, amount: float = C.MEMORY_DECAY_AMOUNT, min_reinforcement: float = C.MEMORY_MIN_REINFORCEMENT) -> None:
        kept: List[MemoryArtifact] = []

        for artifact in self.artifacts:
            artifact.reinforcement -= amount
            if artifact.reinforcement >= min_reinforcement:
                kept.append(artifact)
            else:
                self.log(
                    f"DROP -> content={artifact.content!r} | "
                    f"context={artifact.context_tag}"
                )

        self.artifacts = kept