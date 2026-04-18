import torch
import warnings
warnings.filterwarnings("ignore")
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
        "content": [{"type": "text", "text": "Say hello in one short sentence."}],
    },
]

text = processor.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = processor(text=text, return_tensors="pt")
inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

generated_ids = model.generate(
    **inputs,
    max_new_tokens=12,
    do_sample=False,
    repetition_penalty=1.1,
    pad_token_id=processor.tokenizer.eos_token_id,
    eos_token_id=processor.tokenizer.eos_token_id,
    return_audio=False,
)

new_tokens = generated_ids[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip())