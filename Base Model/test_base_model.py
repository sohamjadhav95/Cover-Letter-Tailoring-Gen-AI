from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

prompt = "<|system|>\nYou are a helpful assistant.\n<|user|>\nWrite a 3-line cover letter intro for a Data Scientist applying to OpenAI.\n<|assistant|>\n"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("\n📝 Response:\n", response)
