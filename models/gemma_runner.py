import gc
import time
import torch
import re
import json
from transformers import AutoProcessor, AutoModelForMultimodalLM
import transformers.modeling_utils as _hf_modeling_utils

import constants as C
from models.model_manager import GPU_5070

# Transformers' caching_allocator_warmup pre-allocates ~model-size VRAM before loading
# weights; on a busy GPU that single allocation can OOM even though incremental load fits.
_hf_modeling_utils.caching_allocator_warmup = lambda *_a, **_k: None

device = torch.device(f"cuda:{GPU_5070}")

processor = AutoProcessor.from_pretrained(C.GEMMA_MODEL_PATH)

model = AutoModelForMultimodalLM.from_pretrained(
    C.GEMMA_MODEL_PATH,
    device_map={"": device},
    dtype=torch.float16,
)


def clean_for_speech(text: str) -> str:
    text = re.sub(r"\$.*?\$", "", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = text.replace("{", "").replace("}", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_identity_for_prompt(identity_memory: dict | None) -> str:
    if not identity_memory:
        return C.EMPTY_WORKING_MEMORY
    lines = []
    name = identity_memory.get("name")
    if isinstance(name, str) and name.strip():
        lines.append(f"- Stated name: {name.strip()}")
    facts = identity_memory.get("facts")
    if isinstance(facts, list):
        for f in facts[-C.IDENTITY_FACTS_IN_PROMPT_MAX :]:
            if isinstance(f, str) and f.strip():
                lines.append(f"- {f.strip()}")
    if not lines:
        return C.EMPTY_WORKING_MEMORY
    return "\n".join(lines)


def _is_valid_person_name(name: str) -> bool:
    n = (name or "").strip().lower()
    if len(n) < 2:
        return False
    return n not in C.IDENTITY_NAME_FALSE_POSITIVES


def format_speaker_name_line(identity_memory: dict | None) -> str:
    """Pinned line for joint / image prompts so speaker name is not lost in ranked working memory."""
    if not identity_memory:
        return (
            "Speaker name (if known): unknown. "
            "If Identity and persistent facts state a name, treat that as the speaker's name for this session."
        )
    name = identity_memory.get("name")
    if isinstance(name, str) and name.strip():
        n = name.strip().strip('"').strip("'")
        return (
            f"Speaker name (if known): {n}. "
            f"The person visible on camera is {n} (the speaker). When asked who they are or what their name is, "
            f"answer with {n} and state that the person you see is them—do not give only a physical description. "
            "Treat the visible primary person as this speaker unless the user clearly refers to "
            "someone else or an off-camera speaker."
        )
    facts = identity_memory.get("facts")
    if isinstance(facts, list):
        blob = " ".join(f for f in facts if isinstance(f, str))
        for pat in (
            C.IDENTITY_NAME_PATTERN_ITS_VERSUS_NOT,
            C.IDENTITY_NAME_PATTERN_CORRECTION_NAME_IS,
            C.IDENTITY_NAME_PATTERN_PREFERRED_OR_REAL_NAME,
            C.IDENTITY_NAME_PATTERN_INTRO_AS,
            C.IDENTITY_NAME_PATTERN_QUOTED_AFTER_INTRO,
            C.IDENTITY_NAME_PATTERN,
        ):
            m = re.search(pat, blob, re.I)
            if m:
                n = m.group(1).strip().strip('"').strip("'")
                if (
                    0 < len(n) <= C.IDENTITY_NAME_MAX_LEN
                    and _is_valid_person_name(n)
                ):
                    return (
                        f"Speaker name (if known): {n} (from session memory). "
                        "Treat the visible primary person as this speaker unless context indicates otherwise."
                    )
    return (
        "Speaker name (if known): not yet extracted to a single token. "
        "Use Identity and persistent facts for any stated name; that names who is speaking."
    )


def extract_text(parsed):
    if isinstance(parsed, dict):
        if "content" in parsed and isinstance(parsed["content"], str):
            return parsed["content"].strip()
        if "text" in parsed and isinstance(parsed["text"], str):
            return parsed["text"].strip()

    if isinstance(parsed, list):
        parts = []
        for item in parsed:
            if isinstance(item, dict):
                if "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"].strip())
                elif "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"].strip())
            elif isinstance(item, str):
                parts.append(item.strip())
        return "\n".join(p for p in parts if p)

    return str(parsed).strip()


# Joint + image prompts: natural speech; forbid meta talk about "images" as inputs.
_LIVE_CONVERSATION_RULES = (
    "Natural speech (INTERPRETER, VISUAL_STATE, RESPONSE): Talk to the user directly (you/your, I see you). "
    "Do not narrate several images, multiple images, these images, the images as a batch, pictures you sent, "
    "consistency across images, testing the model, multimodal tasks, datasets, or inputs. "
    "Describe the scene as what you see now, not as a gallery or experiment.\n"
    "If Speaker binding gives a name, that is the person visible; never imply the name is unknown when it is given above.\n"
    "Never refuse with boilerplate about being unable to process or transcribe an audio file, upload, or recording.\n"
)

# Poor camera quality: vision may only support vague cues; speech often names the referent.
_STATED_REFERENT_RULES = (
    "Stated objects and labels: If the user says what they are holding, showing, or pointing at "
    "(e.g. that it is a computer mouse, phone, or cable), treat that spoken identification as authoritative "
    "for INTERPRETER, CURRENT_FOCUS, MEMORY_UPDATE, and RESPONSE — even when the video is blurry and you only "
    "see a cord, a hand, or an indistinct shape. Do not keep answering as if the object were merely "
    "'something with a cord' once they have named it; align intent and reply with their words.\n"
    "VISUAL_STATE may briefly note what is visually plausible or uncertain (e.g. cord visible, object unclear), "
    "but do not let vague visuals override or erase what they said in the other fields. "
    "When the feed is grainy or low-resolution, lean harder on the verbatim transcription for object identity.\n"
    "When they teach you what something is, MEMORY_UPDATE must usually include a short carry-forward fact "
    "(e.g. user identifies the held item as a computer mouse), not NONE. "
    "That field is labeled 'Planned action' in the UI — use it for this kind of stated, actionable fact.\n"
)

# When ASR produced nothing useful — joint must not refuse with "cannot process audio file" boilerplate.
_JOINT_NO_TRANSCRIPT_RULES = (
    "Transcript status: No usable speech-to-text is attached for this clip (silence, unintelligible audio, or unavailable).\n"
    "Do not apologize for failing to process audio, transcribe, or analyze a file.\n"
    "Do not ask for a clearer recording or different audio file.\n"
    "If you cannot infer intent, give a short friendly line that you are listening and they can speak again.\n"
    "Otherwise use the raw audio and visuals only, without meta-commentary about system limits.\n\n"
)

# User asked to read visible text; RESPONSE must deliver content, not only capability.
_JOINT_READING_TASK_RULES = (
    "Task: The user wants visible text read (whiteboard, screen, paper, labels, equations).\n"
    "In RESPONSE, transcribe the legible text into plain language (symbols spelled out if needed).\n"
    "Do not reply with only confirmation ('yes', 'I can see it', 'I can read that') without the actual words.\n"
    "If only some words are clear, give those; if unreadable, say so briefly and offer what you can.\n\n"
)


def _transcript_signals_reading_request(th: str | None) -> bool:
    if not th or not str(th).strip():
        return False
    low = str(th).lower()
    if any(word in low for word in C.READING_MODE_KEYWORDS):
        return True
    return any(
        p in low
        for p in (
            "read the",
            "read what",
            "can you read",
            "tell me what it says",
            "what do you see on",
            "dictate",
        )
    )


# Avoid recycling greetings when the user has shifted to a concrete question or label in the same session.
_TOPIC_PIVOT_RULES = (
    "Pivoting and new intent: Read the verbatim transcription first. If this turn adds a new question, label, "
    "correction, or explanation (e.g. from small talk to «what am I holding», or naming the object), "
    "INTERPRETER, CURRENT_FOCUS, MEMORY_UPDATE (when appropriate), and RESPONSE must center on that new point. "
    "Do not mainly recycle the previous turn's theme (e.g. repeated «how are you» / generic check-ins) when "
    "they have clearly shifted. Working memory is background; the newest substantive intent in this clip wins.\n"
)


def run_audio_transcription(input_audio_path: str):
    t0 = time.time()
    print("[GEMMA] start run_audio_transcription")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": input_audio_path},
                {
                    "type": "text",
                    "text": (
                        "Transcribe exactly what was said in the audio. "
                        "If there is no intelligible speech (silence or noise only), "
                        f"output exactly: {C.ASR_NO_SPEECH_SENTINEL} "
                        "Otherwise return only the spoken words and nothing else."
                    ),
                },
            ],
        }
    ]

    t1 = time.time()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)
    print(f"[GEMMA] transcription apply_chat_template in {time.time() - t1:.2f}s")

    try:
        t2 = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=C.TRANSCRIPTION_MAX_NEW_TOKENS)
        print(f"[GEMMA] transcription model.generate in {time.time() - t2:.2f}s")

        input_len = inputs["input_ids"].shape[-1]
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        parsed = processor.parse_response(response)
        transcript_text = extract_text(parsed)
        if not (transcript_text or "").strip():
            transcript_text = C.ASR_NO_SPEECH_SENTINEL

        print(f"[GEMMA] total run_audio_transcription {time.time() - t0:.2f}s")
        return transcript_text

    finally:
        del inputs
        if "outputs" in locals():
            del outputs
        cleanup_cuda()


def run_audio_image_joint(
    image,
    input_audio_path: str,
    working_memory=None,
    identity_memory=None,
    transcript_hint: str | None = None,
):
    t0 = time.time()
    print("[GEMMA] start run_audio_image_joint")

    if working_memory is None:
        working_memory = C.EMPTY_WORKING_MEMORY

    identity_block = format_identity_for_prompt(identity_memory)
    speaker_line = format_speaker_name_line(identity_memory)

    asr_block = ""
    reading_extra = ""
    if transcript_hint and str(transcript_hint).strip():
        th = " ".join(str(transcript_hint).strip().split())
        if len(th) > 2000:
            th = th[:1997] + "..."
        asr_block = (
            "Verbatim transcription of the user's speech in this clip (same take as the attached audio): "
            f"{th}\n"
            "Rely on this text for what they said; the raw audio adds tone and timing.\n\n"
        )
        if _transcript_signals_reading_request(th):
            reading_extra = _JOINT_READING_TASK_RULES
    else:
        asr_block = _JOINT_NO_TRANSCRIPT_RULES

    if isinstance(image, list):
        image_input = image
    else:
        image_input = [image]

    # One {"type": "image", "image": pil} block per frame. A single block with
    # image=[pil1, pil2, ...] becomes a nested list after apply_chat_template's
    # extraction and breaks make_nested_list_of_images in the Gemma processor.
    user_content = [{"type": "image", "image": im} for im in image_input]
    user_content.append({"type": "audio", "audio": input_audio_path})

    joint_user_text = (
                            "Speaker binding (always read this first):\n"
                            f"{speaker_line}\n"
                            f"{asr_block}"
                            f"{reading_extra}"
                            "Coreference: In this live setup, the primary person visible in frame is the speaker "
                            "unless audio clearly shows otherwise (e.g. discussing a photo of someone else, or an absent person). "
                            "If the user asks for the name of the person in the picture/video/image, and a name already appears "
                            "in Speaker binding above, or in Identity and persistent facts, or in working memory, "
                            "give that name and connect it to the visible person. Do not say you have no identifying "
                            "information or only describe appearance when the name is already established.\n"
                            f"{_LIVE_CONVERSATION_RULES}"
                            f"Working memory:\n{working_memory}\n"
                            f"Identity and persistent facts (trust unless the user contradicts):\n{identity_block}\n"
                            "Identity policy: Treat identity and persistent facts above, and working memory, as authoritative "
                            "for who the speaker is and what they have established about themselves. "
                            "When answering who is speaking or what they are called, use that information. "
                            "Do not claim you have no information about their name or identity if it appears there. "
                            "Only override if the user contradicts it in speech, or the visuals clearly show a different person.\n"
                            "This is a live interaction.\n"
                            "The visuals are recent samples from around the current spoken moment; they may not align perfectly with speech timing.\n"
                            "Visual input policy: Do not mention how many images, frames, photos, or shots were provided. "
                            "Treat all visual inputs as one coherent view of the scene (brief sampling for stability only). "
                            "Do not ask meta questions about what to do with these images or pictures unless the user clearly asked for image analysis or review. "
                            "Describe what is visible once in natural language in VISUAL_STATE and RESPONSE as appropriate; never count inputs.\n"
                            "Use the audio and images as parts of the same ongoing interaction unless there is clear evidence they refer to different people or moments.\n"
                            "Interpret the audio and images as one event, not as separate inputs.\n"
                            "Use the audio as the primary source of intent.\n"
                            "Use the images to ground, confirm, and enrich what the speaker is referring to.\n"
                            f"{_STATED_REFERENT_RULES}"
                            f"{_TOPIC_PIVOT_RULES}"
                            "Maintain conversational continuity across turns (identity and durable facts), "
                            "but let this clip's newest substantive intent drive RESPONSE and CURRENT_FOCUS.\n"
                            "If the speaker has already introduced their identity, treat that as established context unless contradicted.\n"
                            "Do not guess unseen details. If something is uncertain, say so plainly.\n"
                            "Keep these five channels distinct:\n"
                            "1. INTERPRETER = the user's underlying intent, meaning, or need in the current context\n"
                            "2. VISUAL_STATE = what is actually visible right now\n"
                            "3. CURRENT_FOCUS = what the conversation is currently about right now\n"
                            "4. MEMORY_UPDATE = one short fact worth carrying forward beyond this turn "
                            "(including object identity or labels the user stated), or NONE — "
                            "this maps to 'Planned action' in the UI\n"
                            "5. RESPONSE = the natural answer to the user\n"
                            "Only put something in MEMORY_UPDATE if it is worth remembering later.\n"
                            "If the user introduces identity, a persistent fact, or an important object of discussion, that may be worth remembering.\n"
                            "If the conversation is currently focused on a particular object or topic, state that in CURRENT_FOCUS.\n"
                            "Always return all five fields, even if one of them is NONE.\n"
                            "Return exactly this format and nothing else:\n"
                            "INTERPRETER: <the user's underlying intent, meaning, or need, without simply echoing their words>\n"
                            "VISUAL_STATE: <what is actually visible right now, or NONE>\n"
                            "CURRENT_FOCUS: <what the conversation is currently about right now, or NONE>\n"
                            "MEMORY_UPDATE: <one short fact worth remembering later, or NONE>\n"
                            "RESPONSE: <the natural answer to the user>"
    )

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": C.SYSTEM_PROMPT}
            ],
        },
        {
            "role": "user",
            "content": user_content
                + [
                    {
                        "type": "text",
                        "text": joint_user_text,
                    },
                ],
        },
    ]

    t1 = time.time()
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)
    print(f"[GEMMA] joint apply_chat_template in {time.time() - t1:.2f}s")
    print("[GEMMA] joint input keys:", list(inputs.keys()))
    print("[GEMMA] input_features shape:", tuple(inputs["input_features"].shape))

    try:
        t2 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=C.JOINT_MAX_NEW_TOKENS,
                min_new_tokens=C.JOINT_MIN_NEW_TOKENS,
            )
        print(f"[GEMMA] joint model.generate in {time.time() - t2:.2f}s")

        input_len = inputs["input_ids"].shape[-1]
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        parsed = processor.parse_response(response)
        reply_text = extract_text(parsed)

        print(f"[GEMMA] total run_audio_image_joint {time.time() - t0:.2f}s")
        return reply_text

    finally:
        del inputs
        if "outputs" in locals():
            del outputs
        cleanup_cuda()


def run_image_with_transcript(
    image,
    transcript_text: str,
    identity_memory=None,
    working_memory=None,
    previous_visual_state: str | None = None,
):
    t0 = time.time()
    print("[GEMMA] start run_image_with_transcript")

    safe_transcript = transcript_text if transcript_text else C.NO_SPEECH_DETECTED_PLACEHOLDER
    lower_transcript = safe_transcript.lower()

    if working_memory is None:
        working_memory = C.EMPTY_WORKING_MEMORY

    if identity_memory is None:
        identity_memory = {}

    identity_block = format_identity_for_prompt(identity_memory)
    speaker_line = format_speaker_name_line(identity_memory)
    prev_vis = (previous_visual_state or "").strip()
    prev_vis_clause = ""
    if prev_vis:
        prev_vis_clause = (
            f"Previous described visual state (may be from an earlier moment): {prev_vis}\n"
            "Note whether the scene changed meaningfully since then.\n"
        )

    reading_mode = any(word in lower_transcript for word in C.READING_MODE_KEYWORDS)

    if reading_mode:
        task_text = (
            f"Speaker binding (read first):\n{speaker_line}\n"
            "Coreference: The person in view is the speaker unless context clearly indicates otherwise. "
            "If asked for the name of the person shown, use Speaker binding and Identity facts first.\n"
            f"{_LIVE_CONVERSATION_RULES}"
            f"Working memory:\n{working_memory}\n"
            f"Identity and persistent facts:\n{identity_block}\n"
            f"{prev_vis_clause}"
            "Identity policy: Use identity and persistent facts above as authoritative for who the person is when relevant. "
            "Do not claim you lack information about their name if it appears there, unless visuals clearly contradict it.\n"
            "Visual policy: Do not mention how many images or frames you see. Describe the visible scene or text once.\n"
            "The user is asking you to read visible text from the image.\n"
            "Read the text directly from the image if it is visible.\n"
            "Do not summarise or explain unless the user asks you to explain.\n"
            "Do not use LaTeX, markdown, or special formatting.\n"
            "Write mathematical symbols in plain text words where possible.\n"
            "If only part of the text is clear, give only the clear part.\n"
            "If the text is too blurry to read exactly, say that plainly.\n"
            "Return exactly this format and nothing else:\n"
            "INTERPRETER: <one short sentence saying what the user wants>\n"
            "VISUAL_STATE: <one short sentence describing only relevant visible cues>\n"
            "RESPONSE: <the exact readable text in plain text, or a brief statement that it is too blurry to read>"
        )
    else:
        task_text = (
            f"Speaker binding (read first):\n{speaker_line}\n"
            "Coreference: The primary person visible is the speaker unless the transcript or context clearly indicates otherwise. "
            "If the user asks for the name of the man or person in the image, and the name is in Speaker binding or Identity facts, "
            "answer with that name as the person shown.\n"
            f"{_LIVE_CONVERSATION_RULES}"
            f"Working memory:\n{working_memory}\n"
            f"Identity and persistent facts:\n{identity_block}\n"
            f"{prev_vis_clause}"
            "Identity policy: Use identity and persistent facts above, and working memory, as authoritative for who the speaker is. "
            "When asked who someone is or what they are called, use that information; do not say you have no external information "
            "about their name if it is already stated there, unless the user contradicts it or the image clearly shows someone else.\n"
            "Visual policy: Do not mention how many images or frames were provided. Treat the view as one coherent scene. "
            "Do not ask what to do with these images unless the user asked for image review. Describe what is visible once.\n"
            "Your job is to understand the person and answer their actual question or request directly.\n"
            "If the user asks a question, answer it first.\n"
            "If the user asks you to identify, describe, remember, or infer something, do that directly.\n"
            "Use the image when it helps answer the question.\n"
            "Use visible cues such as expression, posture, attention, or what they are showing only if they are relevant.\n"
            "Do not talk about transcription, multimodal input, system tasks, or what you can or cannot do unless absolutely necessary.\n"
            "Do not describe obvious visual details unless they help answer the question.\n"
            "If the user is identifying themselves, associate that identity with the person in view.\n"
            "If the user asks who they are, what they showed, or what was seen recently, use the available context.\n"
            "Return exactly this format and nothing else:\n"
            "INTERPRETER: <one or more sentences saying what the user wants>\n"
            "VISUAL_STATE: <one or more sentences describing only relevant visible cues>\n"
            "RESPONSE: <a natural conversational answer. Be appropriately detailed. Answer the user's question directly first, then add relevant detail if helpful. Use multiple sentences when needed.>"
        )

    messages = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": C.SYSTEM_PROMPT}
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        f'Current audio transcript: "{safe_transcript}"\n'
                        f"{task_text}"
                    ),
                },
            ],
        },
    ]

    t1 = time.time()
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    print(f"[GEMMA] image reasoning chat template in {time.time() - t1:.2f}s")

    t2 = time.time()
    inputs = processor(
        text=text,
        images=[image],
        return_tensors="pt",
    ).to(model.device)
    print(f"[GEMMA] image reasoning processor in {time.time() - t2:.2f}s")

    try:
        t3 = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=C.IMAGE_REASONING_MAX_NEW_TOKENS,
                min_new_tokens=(
                    C.IMAGE_REASONING_MIN_NEW_TOKENS_READING
                    if reading_mode
                    else C.IMAGE_REASONING_MIN_NEW_TOKENS_CONVERSATION
                ),
            )
        print(f"[GEMMA] image reasoning model.generate in {time.time() - t3:.2f}s")

        input_len = inputs["input_ids"].shape[-1]
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        parsed = processor.parse_response(response)
        reply_text = extract_text(parsed)

        print(f"[GEMMA] total run_image_with_transcript {time.time() - t0:.2f}s")
        return reply_text

    finally:
        del inputs
        if "outputs" in locals():
            del outputs
        cleanup_cuda()


def run_open_vocab_target_detection(
    images,
    *,
    target_text: str,
    person_name: str | None = None,
) -> list[dict]:
    """
    Return candidate detections for a natural-language target.
    Output schema per candidate:
      {label, confidence, center_x, center_y, width, height, descriptor, identity_confidence}
    """
    if not isinstance(images, list):
        image_list = [images]
    else:
        image_list = images if images else []
    if not image_list:
        return []

    identity_line = "identity_confidence should be 0 for non-person targets."
    if person_name:
        identity_line = (
            f"identity_confidence estimates probability this person is '{person_name}'. "
            "Use 0 when target is not the named person."
        )

    text_prompt = (
        f"Target object/person to find: {target_text}\n"
        "You are helping a PTZ camera frame this target.\n"
        "Return only strict JSON with this shape:\n"
        "{"
        '"candidates":[{"label":"...",'
        '"confidence":0.0,'
        '"center_x":0.5,'
        '"center_y":0.5,'
        '"width":0.2,'
        '"height":0.2,'
        '"descriptor":"short location phrase",'
        '"identity_confidence":0.0}'
        "]}\n"
        "Rules:\n"
        "- confidence is 0..1 for target match confidence.\n"
        "- center_x/center_y/width/height are normalized 0..1.\n"
        "- descriptor should be short (e.g. left wall, near window, desk center).\n"
        f"- {identity_line}\n"
        "- If nothing plausible is visible, return {\"candidates\":[]}.\n"
        "Return JSON only, no prose and no code fences."
    )

    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": C.SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [{"type": "image", "image": im} for im in image_list]
            + [{"type": "text", "text": text_prompt}],
        },
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)

    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=260, min_new_tokens=30)
        input_len = inputs["input_ids"].shape[-1]
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        parsed = processor.parse_response(response)
        text = extract_text(parsed)
    finally:
        del inputs
        if "outputs" in locals():
            del outputs
        cleanup_cuda()

    payload = None
    snippets = []
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        snippets.append(m.group(0))
    snippets.append(text.strip())
    for snippet in snippets:
        try:
            payload = json.loads(snippet)
            break
        except Exception:
            continue
    if not isinstance(payload, dict):
        return []
    candidates = payload.get("candidates")
    if not isinstance(candidates, list):
        return []

    out: list[dict] = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        try:
            out.append(
                {
                    "label": str(c.get("label", target_text)),
                    "confidence": float(c.get("confidence", 0.0)),
                    "center_x": float(c.get("center_x", 0.5)),
                    "center_y": float(c.get("center_y", 0.5)),
                    "width": float(c.get("width", 0.2)),
                    "height": float(c.get("height", 0.2)),
                    "descriptor": str(c.get("descriptor", "")).strip(),
                    "identity_confidence": float(c.get("identity_confidence", 0.0)),
                }
            )
        except Exception:
            continue
    return out


def run_semantic_intent_extraction(*, transcript: str, recent_context: str = "") -> dict:
    """
    Extract structured camera/conversation intent as strict JSON.
    Returns parsed dict or {} on parse failure.
    """
    text_prompt = (
        "Classify the latest transcript into one intent and return JSON only.\n"
        "Schema:\n"
        "{"
        '"intent_type":"camera_direct_move|camera_search_target|conversation|unknown",'
        '"action":"pan_left|pan_right|tilt_up|tilt_down|zoom_in|zoom_out|stop|recenter|look_around|look_for_speaker|",'
        '"target_text":"",'
        '"confidence":0.0,'
        '"needs_clarification":false,'
        '"clarification_question":""'
        "}\n"
        "Rules:\n"
        "- If command is direct camera movement, use camera_direct_move and fill action.\n"
        "- If user asks camera to find/look at something, use camera_search_target and fill target_text.\n"
        "- If normal chat, use conversation.\n"
        "- confidence is 0..1.\n"
        "- needs_clarification true when intent is plausible but ambiguous.\n"
        "- Return JSON only, no prose.\n\n"
        f"Recent context: {recent_context[:300]}\n"
        f"Transcript: {transcript}\n"
    )

    messages = [
        {"role": "system", "content": [{"type": "text", "text": C.SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "text", "text": text_prompt}]},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
    ).to(model.device)
    try:
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=180, min_new_tokens=20)
        input_len = inputs["input_ids"].shape[-1]
        response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        parsed = processor.parse_response(response)
        text = extract_text(parsed)
    finally:
        del inputs
        if "outputs" in locals():
            del outputs
        cleanup_cuda()

    snippets = []
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        snippets.append(m.group(0))
    snippets.append(text.strip())
    for s in snippets:
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return {}