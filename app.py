import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import gradio as gr

# === Load your fine-tuned model ===
model_path = "D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\standalone-coverletter-model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)

# Use GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# === Prompt Builder ===
def build_prompt(resume, job_description, custom_instruction=None):
    if custom_instruction:
        instruction = custom_instruction.strip()
    else:
        instruction = "Write a 250-word professional cover letter based on the resume and job description below."

    prompt = (
        f"<|user|>\n{instruction}\n\n"
        f"Resume:\n{resume.strip()}\n\n"
        f"Job Description:\n{job_description.strip()}\n<|assistant|>"
    )
    return prompt

# === Generate Cover Letter ===
def generate_cover_letter(resume, jd, mode, custom_instruction):
    if not resume or not jd:
        return "❌ Please fill in both Resume and Job Description."

    instruction = custom_instruction if mode == "Custom Instruction" else None
    full_prompt = build_prompt(resume, jd, instruction)

    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=1000,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Return only the assistant response part
    if "<|assistant|>" in result:
        return result.split("<|assistant|>")[-1].strip()
    else:
        return result.strip()

# === Gradio UI Setup ===
def launch_app():
    with gr.Blocks() as demo:
        gr.Markdown("## ✨ Cover Letter Generator (TinyLLaMA Fine-Tuned)")

        mode = gr.Radio(
            choices=["Auto Generation", "Custom Instruction"],
            value="Auto Generation",
            label="Select Mode"
        )

        with gr.Row():
            resume = gr.Textbox(lines=10, label="Paste Resume")
            jd = gr.Textbox(lines=10, label="Paste Job Description")

        custom_instruction = gr.Textbox(
            visible=False,
            lines=3,
            label="Custom Instruction (only if selected above)"
        )

        output = gr.Textbox(lines=20, label="📝 Generated Cover Letter")

        def toggle_instruction(selected_mode):
            return gr.update(visible=(selected_mode == "Custom Instruction"))

        mode.change(toggle_instruction, inputs=[mode], outputs=[custom_instruction])

        generate_btn = gr.Button("🚀 Generate Cover Letter")
        generate_btn.click(
            fn=generate_cover_letter,
            inputs=[resume, jd, mode, custom_instruction],
            outputs=output
        )

    demo.launch()

# === Run the app ===
if __name__ == "__main__":
    launch_app()
