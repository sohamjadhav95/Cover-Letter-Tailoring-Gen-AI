from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# === Load model and tokenizer ===
model_path = "D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\standalone-coverletter-model"  # Change if needed
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

# === Prepare test prompt ===
instruction = "Generate a short and personalized cover letter introduction for a Data Scientist applying to OpenAI."
resume = """
John Smith, Data Scientist with 4 years of experience. Skilled in Python, TensorFlow, SQL, and data visualization.
Worked on fraud detection systems and customer churn models. Holds a Master's in Data Science from Stanford University.
"""
job_description = """
OpenAI is seeking a Data Scientist to analyze large-scale datasets and support AI model development.
Candidates must have strong analytical skills and experience with ML frameworks.
"""

prompt = f"<|user|>\n{instruction}\n\nResume:\n{resume}\n\nJob Description:\n{job_description}\n<|assistant|>"

# === Tokenize and generate ===
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1000,
        temperature=0.7,
        top_p=0.95,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

# === Decode and print output ===
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
generated_part = response.split("<|assistant|>")[-1].strip()
print("📝 Generated Cover Letter:\n")
print(generated_part)
