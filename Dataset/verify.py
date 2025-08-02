import json

with open("D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\Dataset\cover_letter_dataset_final_4500.jsonl", "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i >= 5:
            break
        sample = json.loads(line)
        print(f"\nSample {i+1}")
        print("Instruction:", sample["instruction"])
        print("Resume:", sample["resume"])
        print("Job Description:", sample["job_description"])
        print("Output:", sample["output"])
