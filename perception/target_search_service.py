from __future__ import annotations

from dataclasses import dataclass, field
import re
import time

import constants as C
from perception.target_search_engine import SearchResult, TargetSearchEngine
from perception.target_search_intent import parse_clarification_choice, parse_search_intent


@dataclass
class PendingDisambiguation:
    pending_type: str
    target_text: str
    options: list[str] = field(default_factory=list)
    person_mode: bool = False
    person_name: str | None = None
    requested_at: float = field(default_factory=time.time)


@dataclass
class TargetSearchResponse:
    handled: bool
    response_text: str = ""
    interpreter_text: str = ""
    visual_state_text: str = ""
    focus_text: str = ""
    memory_update_text: str = ""
    search_status: str = ""


def _clean_target_label(target: str) -> str:
    return re.sub(r"\s+", " ", (target or "").strip().lower())


class TargetSearchService:
    def __init__(self, engine: TargetSearchEngine | None = None, scene_index=None):
        self.engine = engine or TargetSearchEngine(scene_index=scene_index)
        self.pending: PendingDisambiguation | None = None

    def _build_followup_prompt(self, pending: PendingDisambiguation) -> str:
        opts = [f"{i + 1}) {v}" for i, v in enumerate(pending.options)]
        joined = "; ".join(opts)
        return f"I found multiple {pending.target_text} targets: {joined}. Which one should I focus on?"

    def _resolve_option_index(self, raw_text: str, options: list[str]) -> int:
        low = (raw_text or "").lower()
        for i, opt in enumerate(options):
            tokens = [t for t in re.findall(r"[a-z0-9]+", opt.lower()) if len(t) > 2]
            if any(tok in low for tok in tokens[:4]):
                return i
        return -1

    def _perform_search(
        self,
        *,
        target_text: str,
        person_mode: bool,
        person_name: str | None,
        prefer_descriptor: str | None = None,
    ) -> TargetSearchResponse:
        result = self.engine.search_target(
            target_text=target_text,
            person_name=person_name,
            person_mode=person_mode,
            prefer_descriptor=prefer_descriptor,
        )
        return self._result_to_response(result, person_mode=person_mode, person_name=person_name)

    def _result_to_response(
        self,
        result: SearchResult,
        *,
        person_mode: bool,
        person_name: str | None,
    ) -> TargetSearchResponse:
        self.pending = None

        if result.status == "found":
            label = result.target_text if not person_mode else "you"
            descriptor = ""
            if result.best_candidate and result.best_candidate.descriptor:
                descriptor = f" ({result.best_candidate.descriptor})"
            return TargetSearchResponse(
                handled=True,
                response_text=f"I found {label}{descriptor} and framed it.",
                interpreter_text=f"Camera search succeeded for {label}.",
                visual_state_text=f"PTZ framed target: {label}.",
                focus_text=f"Camera framing {label}",
                memory_update_text=f"Camera can frame {label} via active scan.",
                search_status=result.status,
            )

        if result.status == "ambiguous":
            self.pending = PendingDisambiguation(
                pending_type="target_choice",
                target_text=result.target_text,
                options=result.clarification_options,
                person_mode=person_mode,
                person_name=person_name,
            )
            return TargetSearchResponse(
                handled=True,
                response_text=self._build_followup_prompt(self.pending),
                interpreter_text=f"Camera found multiple candidates for {result.target_text}.",
                visual_state_text=f"Ambiguous target: {result.target_text}.",
                focus_text=f"Clarify which {result.target_text}",
                memory_update_text="NONE",
                search_status=result.status,
            )

        if result.status == "needs_confirmation":
            self.pending = PendingDisambiguation(
                pending_type="person_confirmation",
                target_text="you",
                options=["yes", "no"],
                person_mode=True,
                person_name=person_name,
            )
            return TargetSearchResponse(
                handled=True,
                response_text="I found a likely person and framed them, but identity confidence is low. Is that you?",
                interpreter_text="Camera fallback person match requires confirmation.",
                visual_state_text="Potential person target framed.",
                focus_text="Confirm person identity",
                memory_update_text="NONE",
                search_status=result.status,
            )

        return TargetSearchResponse(
            handled=True,
            response_text=f"I couldn't find {result.target_text} after scanning. Want me to try again?",
            interpreter_text=f"Camera search did not find {result.target_text}.",
            visual_state_text=f"No confident target: {result.target_text}.",
            focus_text=f"Search for {result.target_text}",
            memory_update_text="Camera search failed to find the requested target.",
            search_status=result.status,
        )

    def handle_transcript(
        self,
        transcript_text: str | None,
        *,
        identity_memory: dict | None = None,
    ) -> TargetSearchResponse:
        if not C.PTZ_SEARCH_ENABLED:
            return TargetSearchResponse(handled=False)

        transcript = (transcript_text or "").strip()
        if not transcript:
            return TargetSearchResponse(handled=False)

        if self.pending:
            choice = parse_clarification_choice(transcript)
            if choice.intent_type == "cancel":
                self.pending = None
                return TargetSearchResponse(
                    handled=True,
                    response_text="Okay, I stopped the camera search.",
                    interpreter_text="Camera search canceled.",
                    visual_state_text="Search canceled.",
                    focus_text="NONE",
                    memory_update_text="NONE",
                )

            if self.pending.pending_type == "person_confirmation":
                if choice.intent_type == "confirm_yes":
                    self.pending = None
                    return TargetSearchResponse(
                        handled=True,
                        response_text="Great, I'll stay focused on you.",
                        interpreter_text="Person confirmation accepted.",
                        visual_state_text="Tracking confirmed person.",
                        focus_text="Track user",
                        memory_update_text="User confirmed person framing.",
                    )
                if choice.intent_type == "confirm_no":
                    self.pending = None
                    return TargetSearchResponse(
                        handled=True,
                        response_text="Understood. I couldn't verify your identity in the frame. Please try 'look at me' again from a clearer view.",
                        interpreter_text="Person confirmation rejected.",
                        visual_state_text="Person identity rejected.",
                        focus_text="NONE",
                        memory_update_text="Camera could not confidently re-identify the user.",
                    )
                return TargetSearchResponse(
                    handled=True,
                    response_text="Please answer yes or no so I know whether I found the right person.",
                    interpreter_text="Awaiting person confirmation.",
                    visual_state_text="Pending confirmation.",
                    focus_text="Confirm person identity",
                    memory_update_text="NONE",
                )

            selected_idx = -1
            if choice.intent_type == "clarify" and choice.clarification_index >= 0:
                selected_idx = choice.clarification_index
            elif choice.intent_type == "clarify_text":
                selected_idx = self._resolve_option_index(choice.clarification_freeform, self.pending.options)

            if 0 <= selected_idx < len(self.pending.options):
                chosen = self.pending.options[selected_idx]
                pending = self.pending
                self.pending = None
                return self._perform_search(
                    target_text=pending.target_text,
                    person_mode=pending.person_mode,
                    person_name=pending.person_name,
                    prefer_descriptor=chosen,
                )

            return TargetSearchResponse(
                handled=True,
                response_text=self._build_followup_prompt(self.pending),
                interpreter_text="Awaiting disambiguation answer.",
                visual_state_text="Pending target disambiguation.",
                focus_text=f"Clarify {self.pending.target_text}",
                memory_update_text="NONE",
            )

        intent = parse_search_intent(transcript)
        if intent.intent_type == "cancel":
            return TargetSearchResponse(
                handled=True,
                response_text="No active camera search to cancel.",
                interpreter_text="User issued cancel without pending search.",
                visual_state_text="NONE",
                focus_text="NONE",
                memory_update_text="NONE",
            )

        if intent.intent_type == "none":
            return TargetSearchResponse(handled=False)

        person_name = None
        if identity_memory and isinstance(identity_memory.get("name"), str):
            person_name = identity_memory.get("name", "").strip() or None

        if intent.intent_type == "look_at_me":
            return self._perform_search(
                target_text="person",
                person_mode=True,
                person_name=person_name,
            )

        if intent.intent_type == "find_target":
            target = _clean_target_label(intent.target_text)
            return self._perform_search(
                target_text=target,
                person_mode=False,
                person_name=None,
            )

        return TargetSearchResponse(handled=False)
