import torch
import json
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType
import os

# === Step 1: Load and Format Dataset ===
def load_dataset(path):
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            # Format for instruction-following with proper chat template
            prompt = f"### Instruction:\n{data['instruction']}\n\n### Resume:\n{data['resume']}\n\n### Job Description:\n{data['job_description']}\n\n### Response:\n{data['output']}"
            samples.append({"text": prompt})
    return Dataset.from_list(samples)

# Fix path format for Windows
dataset_path = r"/content/drive/MyDrive/Projects/Cover-Letter-Tailoring-Gen-AI/Dataset/cover_letter_dataset_final_4500.jsonl"
dataset = load_dataset(dataset_path)
dataset = dataset.shuffle(seed=42)

# Split dataset for training and evaluation
train_size = int(0.95 * len(dataset))
train_dataset = dataset.select(range(train_size))
eval_dataset = dataset.select(range(train_size, len(dataset)))

print(f"Training samples: {len(train_dataset)}")
print(f"Evaluation samples: {len(eval_dataset)}")

# === Step 2: Tokenizer ===
model_path = r"/content/drive/MyDrive/Projects/Cover-Letter-Tailoring-Gen-AI/Base/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

# Set padding token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# === Step 3: Load Model with QLoRA-compatible Config ===
# Check if CUDA is available, otherwise use CPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

if device == "cuda":
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
else:
    # For CPU training
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float32
    )

# === Step 4: Apply LoRA ===
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# === Step 5: Tokenize Dataset ===
def tokenize_function(examples, padding, max_length): # Added padding and max_length arguments
    # Tokenize the text with padding
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        padding=padding, # Use the padding argument
        max_length=max_length, # Use the max_length argument
        return_special_tokens_mask=False,
    )

    # For causal LM, labels are the same as input_ids
    tokenized["labels"] = tokenized["input_ids"].copy()

    return tokenized

# Tokenize datasets
print("Tokenizing datasets...")
tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=train_dataset.column_names,
    desc="Tokenizing train dataset",
    fn_kwargs={"padding": "max_length", "max_length": 1024} # Pass padding and max_length to fn_kwargs
)

tokenized_eval = eval_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=eval_dataset.column_names,
    desc="Tokenizing eval dataset",
    fn_kwargs={"padding": "max_length", "max_length": 1024} # Pass padding and max_length to fn_kwargs
)


# === Step 6: Data Collator ===
# Data collator will handle padding for input_ids and labels if not already padded
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,  # We're doing causal LM, not masked LM
    pad_to_multiple_of=8 if device == "cuda" else None
)

# === Step 7: Training Arguments ===
output_dir = "./tinyllama-coverletter"
os.makedirs(output_dir, exist_ok=True)

training_args = TrainingArguments(
    output_dir=output_dir,
    overwrite_output_dir=True,
    per_device_train_batch_size=2 if device == "cuda" else 1,
    per_device_eval_batch_size=2 if device == "cuda" else 1,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    warmup_steps=100,
    logging_dir="./logs",
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    eval_strategy="steps",
    eval_steps=500,
    fp16=device == "cuda",
    dataloader_drop_last=True,
    report_to="none",
    remove_unused_columns=False,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_safetensors=True,
)

# === Step 8: Training Progress Tracker ===
from transformers import TrainerCallback

class ProgressBarCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            percent = (state.global_step / state.max_steps) * 100 if state.max_steps else 0
            print(f"\r🚀 Step {state.global_step}/{state.max_steps} — Loss: {logs['loss']:.4f} — {percent:.2f}% complete", end="")

    def on_evaluate(self, args, state, control, logs=None, **kwargs):
        if logs and "eval_loss" in logs:
            print(f"\n📊 Evaluation - Loss: {logs['eval_loss']:.4f}")

# === Step 9: Trainer ===
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    data_collator=data_collator,
    callbacks=[ProgressBarCallback()]
)

# === Step 10: Train ===
print("Starting training...")
trainer.train()

# === Step 11: Save the final model ===
print("\n💾 Saving the fine-tuned model...")
trainer.save_model()
tokenizer.save_pretrained(output_dir)

# === Step 12: Merge LoRA and save standalone model ===
print("\n🔁 Merging LoRA adapter into base model...")
model = model.merge_and_unload()

standalone_output_path = "./standalone-coverletter-model"
print(f"💾 Saving standalone model to: {standalone_output_path}")
model.save_pretrained(standalone_output_path)
tokenizer.save_pretrained(standalone_output_path)

print("✅ Training complete! Both LoRA and standalone models saved.")

# === Step 13: Test the model ===
print("\n🧪 Testing the model...")
test_instruction = "Create a formal cover letter emphasizing cloud and automation skills."
test_resume = "Name: John Doe\nRole: DevOps Engineer\nExperience: 3 years\nSkills: AWS, Docker, Kubernetes, CI/CD\nProjects:\n- Implemented CI/CD pipelines using Jenkins\n- Migrated infrastructure to AWS\nEducation: B.Tech in Computer Science"
test_job_desc = "We're looking for a DevOps Engineer with cloud experience and automation skills."

test_prompt = f"### Instruction:\n{test_instruction}\n\n### Resume:\n{test_resume}\n\n### Job Description:\n{test_job_desc}\n\n### Response:\n"

inputs = tokenizer(test_prompt, return_tensors="pt", truncation=True, max_length=1024)
if device == "cuda":
    inputs = inputs.to("cuda")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )

response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Generated cover letter:")
print(response.split("### Response:\n")[-1])