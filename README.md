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

## Model Details

### Standalone Cover Letter Model

To download the standalone cover letter model, download the standalone-coverletter-model folder from this Google Drive link: https://drive.google.com/drive/folders/10uorAz6TWSwqhYRH-fW8hHrMTVyEigcx?usp=sharing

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
