# StudyMate Phase 3 — Colab / Kaggle GPU Execution Guide

All tabular models (`E` XGBoost Planner, `G` Stage-1 XGBoost Progress Tracker), `GRU-DKT` Stage-2 pilots, and `TrOCR-small` baseline verification (`CER = 0.0293`) are already completed locally.

To complete full-scale GPU fine-tuning for Modules **B, C/DH, F, and H** (~15–25 minutes total on a free T4/P100 GPU vs ~17+ hours on CPU):

## Step 1 — Run GPU Training on Google Colab (or Kaggle)
1. Open [01_StudyMate_GPU_Full_Training.ipynb](file:///e:/edi%20studymate/ml_pipeline/colab_kaggle/01_StudyMate_GPU_Full_Training.ipynb) in **Google Colab** (`Runtime -> Change runtime type -> T4 GPU`) or **Kaggle** (`Accelerator -> GPU T4 x2 / P100`).
2. Upload **`D:\StudyMateData\studymate_gpu_bundle.zip`** (`11.22 MB`) when prompted in Cell 1 (or attach it as a Kaggle Dataset).
3. Run **Cells 1 through 7** sequentially:
   - Cell 3: Full Module `B` (`distilbert-base-uncased`, 3,025 samples, 4 epochs)
   - Cell 4: Full Modules `C & DH` (`BAAI/bge-small-en-v1.5` LoRA, 3 epochs + automatic negative transfer check)
   - Cell 5: Full Module `F` (`flan-t5-small` `quiz_gen` LoRA, 6,000 SciQ samples, structured key-value format)
   - Cell 6: Full Module `H` (`flan-t5-small` `rag_qa` LoRA, 5,097 SQuAD v2 samples w/ abstention)
   - Cell 7: Runs `select_best_checkpoints.py` and downloads **`studymate_trained_checkpoints.zip`**.

## Step 2 — Import Trained GPU Checkpoints Back to `D:\`
1. Save the downloaded `studymate_trained_checkpoints.zip` into **`D:\StudyMateData\studymate_trained_checkpoints.zip`**.
2. Run locally from `E:\edi studymate`:
   ```powershell
   $env:PYTHONPATH = "E:\edi studymate"
   E:\edi studymate\.venv\Scripts\python.exe -m ml_pipeline.colab_kaggle.import_cloud_checkpoints
   ```
   This extracts all GPU checkpoints, CSV logs, SVG curves, and JSON evaluation reports into `D:\StudyMateData\` and refreshes `D:\StudyMateData\checkpoints\best_models_manifest.json`.

## Optional Step 3 — Custom Handwritten Notes Adaptation (Later)
Once your team uploads verified handwritten line crops (`D:\StudyMateData\custom\annotation_candidates\handwritten_lines_candidates.jsonl`), use [02_StudyMate_Custom_Handwritten_TrOCR_Optional.ipynb](file:///e:/edi%20studymate/ml_pipeline/colab_kaggle/02_StudyMate_Custom_Handwritten_TrOCR_Optional.ipynb).
