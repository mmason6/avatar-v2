import torch
import soundfile as sf
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from models.model_manager import GPU_5070

device = torch.device(f"cuda:{GPU_5070}")
print(f"Running on: {torch.cuda.get_device_name(device.index)}")

model_path = "/home/malmason/models/qwen-omni-3b"
audio_path = "/home/malmason/test.wav"
output_audio_path = "/home/malmason/output.wav"

processor = AutoProcessor.from_pretrained(model_path)

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    model_path,
    device_map={"": device},
    torch_dtype=torch.float16,
)

conversation = [
    {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
            }
        ],
    },
    {
        "role": "user",
        "content": [
            {"type": "audio", "path": audio_path},
            {"type": "text", "text": "Transcribe exactly what I said in one sentence and then reply briefly."}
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

text_ids, audio = model.generate(
    **inputs,
    max_new_tokens=80,
    do_sample=False,
    pad_token_id=processor.tokenizer.eos_token_id,
    eos_token_id=processor.tokenizer.eos_token_id,
    return_audio=True,
)

new_tokens = text_ids[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip())

print("audio shape before squeeze:", audio.shape)

audio_np = audio.detach().float().cpu().numpy().squeeze()

print("audio shape after squeeze:", audio_np.shape)

sf.write(output_audio_path, audio_np, 24000)

print(f"Saved audio to: {output_audio_path}")