import gc
import time
import torch
import soundfile as sf
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from models.model_manager import GPU_5070

MODEL_PATH = "/home/malmason/models/qwen-omni-3b"

SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)

device = torch.device(f"cuda:{GPU_5070}")
processor = AutoProcessor.from_pretrained(MODEL_PATH)
model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    device_map={"": device},
    torch_dtype=torch.float16,
)


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_audio_transcription(input_audio_path: str):
    t0 = time.time()
    print("[QWEN] start run_audio_transcription")

    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "path": input_audio_path},
                {
                    "type": "text",
                    "text": (
                        "Transcribe exactly what was said in the audio. "
                        "Return only the transcript text and nothing else."
                    ),
                },
            ],
        },
    ]

    print(f"[QWEN] transcription conversation built in {time.time() - t0:.2f}s")

    t1 = time.time()
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    print(f"[QWEN] transcription apply_chat_template in {time.time() - t1:.2f}s")

    t2 = time.time()
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    print(f"[QWEN] transcription move inputs to device in {time.time() - t2:.2f}s")

    try:
        t3 = time.time()
        with torch.no_grad():
            result = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        print(f"[QWEN] transcription model.generate in {time.time() - t3:.2f}s")

        t4 = time.time()
        text_ids = result[0] if isinstance(result, tuple) else result
        new_tokens = text_ids[:, inputs["input_ids"].shape[1]:]
        transcript_text = processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        print(f"[QWEN] transcription decode in {time.time() - t4:.2f}s")
        print(f"[QWEN] total run_audio_transcription {time.time() - t0:.2f}s")

        return transcript_text

    finally:
        del inputs
        if "result" in locals():
            del result
        if "text_ids" in locals():
            del text_ids
        if "new_tokens" in locals():
            del new_tokens
        cleanup_cuda()


def run_image_with_transcript(image, transcript_text: str):
    t0 = time.time()
    print("[QWEN] start run_image_with_transcript")

    safe_transcript = transcript_text if transcript_text else "No speech was clearly detected."

    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {
                    "type": "text",
                    "text": (
                        f'The audio transcript is: "{safe_transcript}"\n'
                        "You must use both the transcript and the image.\n"
                        "Return exactly this format and nothing else.\n"
                        "INTERPRETER: <one short sentence saying what the user wants>\n"
                        "RESPONSE: <one short helpful sentence that uses both what was heard and what was seen>\n"
                        "If the transcript is empty or unclear, say so briefly but still use the image."
                    ),
                },
            ],
        },
    ]

    print(f"[QWEN] image reasoning conversation built in {time.time() - t0:.2f}s")

    t1 = time.time()
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    )
    print(f"[QWEN] image reasoning apply_chat_template in {time.time() - t1:.2f}s")

    t2 = time.time()
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    print(f"[QWEN] image reasoning move inputs to device in {time.time() - t2:.2f}s")

    try:
        t3 = time.time()
        with torch.no_grad():
            result = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        print(f"[QWEN] image reasoning model.generate in {time.time() - t3:.2f}s")

        t4 = time.time()
        text_ids = result[0] if isinstance(result, tuple) else result
        new_tokens = text_ids[:, inputs["input_ids"].shape[1]:]
        reply_text = processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()
        print(f"[QWEN] image reasoning decode in {time.time() - t4:.2f}s")
        print(f"[QWEN] total run_image_with_transcript {time.time() - t0:.2f}s")

        return reply_text

    finally:
        del inputs
        if "result" in locals():
            del result
        if "text_ids" in locals():
            del text_ids
        if "new_tokens" in locals():
            del new_tokens
        cleanup_cuda()


def speak_text_chunk(text: str, output_audio_path: str):
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Speak this text exactly as written:\n{text}"}
            ],
        },
    ]

    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(device)

    try:
        with torch.no_grad():
            text_ids, audio = model.generate(
                **inputs,
                max_new_tokens=80,
                do_sample=False,
                pad_token_id=processor.tokenizer.eos_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
                return_audio=True,
            )

        audio_np = audio.detach().float().cpu().numpy().reshape(-1)
        sf.write(output_audio_path, audio_np, 24000)

        return output_audio_path

    finally:
        del inputs
        if "text_ids" in locals():
            del text_ids
        if "audio" in locals():
            del audio
        if "audio_np" in locals():
            del audio_np
        cleanup_cuda()