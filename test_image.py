import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5OmniForConditionalGeneration
from models.model_manager import GPU_5070


device = torch.device(f"cuda:{GPU_5070}")
print(f"Running on: {torch.cuda.get_device_name(device.index)}")

model_path = "/home/malmason/models/qwen-omni-3b"

processor = AutoProcessor.from_pretrained(model_path)

model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
    model_path,
    device_map={"": device},
    torch_dtype=torch.float16,
)


# --- LOAD IMAGE (replace path) ---

image = Image.open("/home/malmason/test.png").convert("RGB")


# --- PROMPT ---

messages = [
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
            {"type": "image", "image": image},
            {"type": "text", "text": "Describe what you can see in one sentence."}
        ],
    },
]


text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = processor(text=text, images=image, return_tensors="pt")
inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}


output = model.generate(
    **inputs,
    max_new_tokens=30,
    do_sample=False,
    pad_token_id=processor.tokenizer.eos_token_id,
    eos_token_id=processor.tokenizer.eos_token_id,
    return_audio=False,
)


new_tokens = output[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip())