# Cover Letter Tailoring Gen AI

**[⬇️ Download the Entire Project (with Models) from Google Drive](https://drive.google.com/drive/folders/1dBJrbb5CFp2b-_7txAjpteh__X25quHx?usp=sharing)**


A project for generating professional, tailored cover letters using a fine-tuned TinyLlama-1.1B-Chat language model. The system supports both an interactive Gradio web app and custom training/fine-tuning workflows (local and Colab).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Directory Structure](#directory-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
  - [Gradio Web App](#gradio-web-app)
  - [Training & Fine-Tuning](#training--fine-tuning)
- [Dataset](#dataset)
- [Model Details](#model-details)
- [Requirements](#requirements)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

This project provides an end-to-end pipeline for generating customized cover letters using a Large Language Model (TinyLlama-1.1B-Chat) fine-tuned on a dataset of resumes, job descriptions, and instructions. It includes:

- A Gradio-based web UI for easy interaction.
- Scripts for local and Colab-based fine-tuning.
- Utilities for dataset management and model evaluation.

---

## Features

- Generate cover letters tailored to specific resumes and job descriptions.
- Support for both automatic and custom instruction modes.
- Fine-tuning scripts for local and Colab environments.
- Model checkpointing and LoRA adapter support.
- Example dataset and prompt formatting utilities.

---

## Directory Structure

```
├── app.py                         # Gradio web app for interactive use
├── requirements.txt               # Python dependencies
├── Local_train+fine_tune.py       # Local training and fine-tuning script
├── Colab_train+fine_tune.py       # Colab-compatible training script
├── test_model.py                  # Model testing script
├── Cover_Letter_Tailoring_Gen_Al.ipynb # Jupyter notebook for experiments
├── Dataset/                       # Contains training data and utilities
├── Base Model/                    # Base TinyLlama model files
├── LoRA checkpoints (Transfer Learning)/ # LoRA adapter checkpoints
├── standalone-coverletter-model/  # Standalone fine-tuned model
```

---

## Setup & Installation

1. **Clone the repository**  
   ```bash
   git clone <repo_url>
   cd Cover-Letter-Tailoring-Gen-AI
   ```

2. **Install dependencies**  
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

### ⚡️ Run on Google Colab (if you do not have a local GPU)

If you do not have access to a local GPU, you can run training and inference on Google Colab:

- Open `Colab_train+fine_tune.py` or `Cover_Letter_Tailoring_Gen_Al.ipynb` in [Google Colab](https://colab.research.google.com/).
- Upload/download the full project (with models) from the [Google Drive link above](https://drive.google.com/drive/folders/1dBJrbb5CFp2b-_7txAjpteh__X25quHx?usp=sharing) for easy setup.
- Make sure to adjust file paths as needed for Colab's environment.

### Gradio Web App

To launch the web app for generating cover letters:
```bash
python app.py
```
- Paste your resume and job description.
- Choose between "Auto Generation" or "Custom Instruction" mode.
- Click "Generate Cover Letter".

### Training & Fine-Tuning

- **Local Training:**  
  Edit paths as needed in `Local_train+fine_tune.py` and run:
  ```bash
  python Local_train+fine_tune.py
  ```

- **Colab Training:**  
  Open `Colab_train+fine_tune.py` or the notebook in Google Colab and follow the instructions.

---

## Dataset

- The dataset is stored in `Dataset/cover_letter_dataset_final_4500.jsonl`.
- Each entry contains: `instruction`, `resume`, `job_description`, and `output` (target cover letter).
- See `Dataset/verify.py` for a sample reader.

---

## Model Details

- **Base Model:** TinyLlama-1.1B-Chat-v1.0 ([GitHub](https://github.com/jzhang38/TinyLlama))
- **Fine-tuning:** LoRA adapters and standalone model are provided.
- **Frameworks:** PyTorch, HuggingFace Transformers, PEFT, Gradio, bitsandbytes.

---

## Requirements

See `requirements.txt`:
```
torch>=2.1.0
transformers>=4.40.0
gradio>=4.14.0
bitsandbytes>=0.41.0
peft>=0.7.0
accelerate>=0.24.0
```

---

## Acknowledgements

- [TinyLlama Project](https://github.com/jzhang38/TinyLlama)
- HuggingFace Transformers & Datasets
- Gradio for UI

---

**Note:**  
- For large model files, download instructions may be provided in `Base Model/` and `standalone-coverletter-model/`.
- For advanced usage, see code comments and model card templates in the LoRA checkpoints.
