with open("cover_letter_dataset_final_4500.jsonl", "w", encoding="utf-8") as out:
    for file in [
        "D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\Dataset\Raw\cover_letter_dataset_1000_improved.jsonl",
        "D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\Dataset\Raw\cover_letter_dataset_1500_expanded.jsonl",
        "D:\Temperory Works\Projects\Cover-Letter-Tailoring-Gen-AI\Dataset\Raw\cover_letter_dataset_2000_improved.jsonl"
    ]:
        with open(f"{file}", "r", encoding="utf-8") as f:
            out.writelines(f)
