import re

import constants as C


def split_interpreter_and_response(text: str):
    interpreter = ""
    response = text

    if "INTERPRETER:" in text and "RESPONSE:" in text:
        left, right = text.split("RESPONSE:", 1)
        interpreter = left.replace("INTERPRETER:", "").strip()
        response = right.strip()

    return interpreter, response

def split_response_into_chunks(text: str, max_chars: int = C.TTS_CHUNK_MAX_CHARS):
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue

        if len(current) + len(sentence) + 1 <= max_chars:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            current = sentence

    if current:
        chunks.append(current)

    return chunks