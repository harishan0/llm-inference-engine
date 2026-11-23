"""Run the GPT-2 CPU installation smoke test."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cpu"
dtype = torch.float32
model_name = "gpt2"

print(f"Device: {device}")
print(f"PyTorch version: {torch.__version__}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

inputs = tokenizer("Hello, world", return_tensors="pt").to(device)
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=20)
print(f"Generated: {tokenizer.decode(outputs[0])}")
print("Setup verified successfully.")
