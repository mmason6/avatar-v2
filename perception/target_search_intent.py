from __future__ import annotations

from dataclasses import dataclass
import re


_CANCEL_PHRASES = (
    "cancel",
    "stop searching",
    "never mind",
    "nevermind",
    "forget it",
    "abort",
    "stop that",
)

_YES_PHRASES = ("yes", "yeah", "yep", "correct", "that's me", "that is me")
_NO_PHRASES = ("no", "nope", "not me", "wrong person", "that is not me")

_SEARCH_PREFIXES = (
    "look at ",
    "look for ",
    "find ",
    "search for ",
    "locate ",
    "focus on ",
    "point at ",
    "show me ",
)

_STOPWORDS = {
    "the",
    "a",
    "an",
    "please",
    "just",
    "camera",
    "for",
    "to",
    "at",
}

_ORDINAL_WORDS = {
    "first": 0,
    "1st": 0,
    "one": 0,
    "left": 0,
    "second": 1,
    "2nd": 1,
    "two": 1,
    "right": 1,
    "third": 2,
    "3rd": 2,
    "three": 2,
    "fourth": 3,
    "4th": 3,
    "four": 3,
}


@dataclass(frozen=True)
class SearchIntent:
    intent_type: str
    target_text: str = ""
    clarification_index: int = -1
    clarification_freeform: str = ""


def _normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return " ".join(str(text).lower().strip().split())


def _trim_target(raw_target: str) -> str:
    target = re.sub(r"[?.!,;]+$", "", raw_target.strip().lower())
    words = [w for w in target.split() if w and w not in _STOPWORDS]
    cleaned = " ".join(words).strip()
    return cleaned or target


def parse_search_intent(transcript: str | None) -> SearchIntent:
    text = _normalize_text(transcript)
    if not text:
        return SearchIntent(intent_type="none")

    if any(p in text for p in _CANCEL_PHRASES):
        return SearchIntent(intent_type="cancel")

    if text in _YES_PHRASES or any(text.startswith(f"{p} ") for p in _YES_PHRASES):
        return SearchIntent(intent_type="confirm_yes")
    if text in _NO_PHRASES or any(text.startswith(f"{p} ") for p in _NO_PHRASES):
        return SearchIntent(intent_type="confirm_no")

    if re.search(r"\b(look at me|find me|where am i|track me)\b", text):
        return SearchIntent(intent_type="look_at_me", target_text="me")

    for prefix in _SEARCH_PREFIXES:
        if text.startswith(prefix):
            target = _trim_target(text[len(prefix) :])
            if target in {"me", "myself", "us"}:
                return SearchIntent(intent_type="look_at_me", target_text="me")
            if target:
                return SearchIntent(intent_type="find_target", target_text=target)

    # "can you look at the whiteboard" / "please find the keyboard"
    wrapped = re.search(
        r"(?:can you|could you|please)\s+(?:look at|look for|find|search for|locate|focus on)\s+(.+)$",
        text,
    )
    if wrapped:
        target = _trim_target(wrapped.group(1))
        if target in {"me", "myself"}:
            return SearchIntent(intent_type="look_at_me", target_text="me")
        if target:
            return SearchIntent(intent_type="find_target", target_text=target)

    return SearchIntent(intent_type="none")


def parse_clarification_choice(transcript: str | None) -> SearchIntent:
    text = _normalize_text(transcript)
    if not text:
        return SearchIntent(intent_type="none")

    if any(p in text for p in _CANCEL_PHRASES):
        return SearchIntent(intent_type="cancel")
    if text in _YES_PHRASES or any(text.startswith(f"{p} ") for p in _YES_PHRASES):
        return SearchIntent(intent_type="confirm_yes")
    if text in _NO_PHRASES or any(text.startswith(f"{p} ") for p in _NO_PHRASES):
        return SearchIntent(intent_type="confirm_no")

    # Numeric option, e.g. "option 2" / "2"
    m = re.search(r"\b(?:option\s*)?([1-9])\b", text)
    if m:
        return SearchIntent(intent_type="clarify", clarification_index=int(m.group(1)) - 1)

    for word, idx in _ORDINAL_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", text):
            return SearchIntent(intent_type="clarify", clarification_index=idx)

    return SearchIntent(intent_type="clarify_text", clarification_freeform=text)
