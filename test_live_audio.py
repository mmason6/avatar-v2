import subprocess
import torch
import soundfile as sf
import sounddevice as sd
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from models.model_manager import GPU_5070

device = torch.device(f"cuda:{GPU_5070}")
print(f"Running on: {torch.cuda.get_device_name(device.index)}")

model_path = "/home/malmason/models/qwen-omni-3b"
input_audio_path = "/home/malmason/live_test.wav"
output_audio_path = "/home/malmason/output.wav"
print(f"VRAM before generate: {torch.cuda.memory_allocated(device) / (1024**3):.2f} GB")
print("Recording 5 seconds of audio...")
subprocess.run(
    ["arecord", "-f", "S16_LE", "-c", "1", "-r", "16000", "-d", "5", input_audio_path],

    check=True,
)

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
            {"type": "audio", "path": input_audio_path},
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
reply_text = processor.batch_decode(
    new_tokens,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)[0].strip()

print(reply_text)

audio_np = audio.detach().float().cpu().numpy().reshape(-1)
sf.write(output_audio_path, audio_np, 24000)
print(f"VRAM after generate: {torch.cuda.memory_allocated(device) / (1024**3):.2f} GB")
print(f"Saved reply audio to: {output_audio_path}")

sd.play(audio_np, 24000)
sd.wait()