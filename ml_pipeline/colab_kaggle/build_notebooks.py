"""Generate ready-to-run Colab/Kaggle Jupyter notebooks for StudyMate Phase 3 GPU training."""

from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent


def md_cell(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in source.splitlines()]}


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def make_notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_gpu_training_notebook() -> Path:
    cells = [
        md_cell(
            "# AI-Powered StudyMate — Phase 3 Full GPU Training (Google Colab / Kaggle)\n\n"
            "This notebook runs full-scale fine-tuning on **T4 / P100 GPU** for:\n"
            "1. **Module B:** `distilbert-base-uncased` (Academic Subject Classifier)\n"
            "2. **Modules C & DH:** `BAAI/bge-small-en-v1.5` + LoRA (Duplicate Detection & Academic Retrieval + Negative Transfer Check)\n"
            "3. **Module F:** `google/flan-t5-small` + LoRA `quiz_gen` (Verified T5 structured key-value MCQ format)\n"
            "4. **Module H:** `google/flan-t5-small` + LoRA `rag_qa` (Grounded QA + explicit abstention)\n\n"
            "**Prerequisites:** Upload `studymate_gpu_bundle.zip` (generated locally on `D:\\StudyMateData\\studymate_gpu_bundle.zip`)."
        ),
        code_cell(
            "# 1. Verify GPU & Setup Workspace (Colab or Kaggle)\n"
            "import os, shutil, zipfile\n"
            "from pathlib import Path\n\n"
            "!nvidia-smi\n\n"
            "IN_KAGGLE = Path('/kaggle/working').exists()\n"
            "WORK_ROOT = Path('/kaggle/working/studymate_cloud' if IN_KAGGLE else '/content/studymate_cloud')\n"
            "WORK_ROOT.mkdir(parents=True, exist_ok=True)\n\n"
            "# Locate studymate_gpu_bundle.zip (uploaded to Colab /content, Drive, or Kaggle input)\n"
            "candidates = [\n"
            "    Path('/content/studymate_gpu_bundle.zip'),\n"
            "    Path('/content/drive/MyDrive/StudyMate/studymate_gpu_bundle.zip'),\n"
            "    *list(Path('/kaggle/input').rglob('studymate_gpu_bundle.zip')) if Path('/kaggle/input').exists() else [],\n"
            "]\n"
            "bundle = next((p for p in candidates if p.exists()), None)\n"
            "if bundle is None:\n"
            "    print('studymate_gpu_bundle.zip not found automatically. Upload it now:')\n"
            "    if not IN_KAGGLE:\n"
            "        from google.colab import files\n"
            "        uploaded = files.upload()\n"
            "        bundle = Path('/content') / next(iter(uploaded.keys()))\n"
            "    else:\n"
            "        raise FileNotFoundError('Add studymate_gpu_bundle.zip as Kaggle Dataset input!')\n\n"
            "with zipfile.ZipFile(bundle, 'r') as zf:\n"
            "    zf.extractall(WORK_ROOT)\n\n"
            "os.environ['STUDYMATE_DATA_ROOT'] = str(WORK_ROOT)\n"
            "os.environ['PYTHONPATH'] = str(WORK_ROOT)\n"
            "os.chdir(WORK_ROOT)\n"
            "print('Extracted bundle to:', WORK_ROOT)"
        ),
        code_cell(
            "# 2. Install/Verify Dependencies (PyTorch CUDA already preinstalled on Colab/Kaggle)\n"
            "!pip -q install -U transformers peft accelerate sentence-transformers datasets rank-bm25\n"
            "import torch\n"
            "print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
        ),
        code_cell(
            "# 3. Module B: DistilBERT Full Academic Subject Classifier\n"
            "!python -m ml_pipeline.train_classifier_distilbert --mode full --epochs 4 --batch-size 32"
        ),
        code_cell(
            "# 4. Modules C & DH: Shared BGE-small-en-v1.5 LoRA + Independent Negative Transfer Check\n"
            "!python -m ml_pipeline.train_embeddings_bge --mode full --epochs 3 --batch-size 32"
        ),
        code_cell(
            "# 5. Module F: FLAN-T5-small Quiz Generation LoRA (Structured Key-Value Format)\n"
            "!python -m ml_pipeline.train_flant5_lora --task quiz_gen --mode full --epochs 3 --batch-size 16"
        ),
        code_cell(
            "# 6. Module H: FLAN-T5-small Grounded RAG QA + Abstention LoRA\n"
            "!python -m ml_pipeline.train_flant5_lora --task rag_qa --mode full --epochs 3 --batch-size 16"
        ),
        code_cell(
            "# 7. Select Best Checkpoints & Export studymate_trained_checkpoints.zip\n"
            "import json, zipfile\n"
            "from pathlib import Path\n\n"
            "!python -m ml_pipeline.select_best_checkpoints\n\n"
            "out_zip = WORK_ROOT.parent / 'studymate_trained_checkpoints.zip'\n"
            "with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:\n"
            "    for folder in ('checkpoints', 'logs', 'eval_reports'):\n"
            "        fdir = WORK_ROOT / folder\n"
            "        if not fdir.exists():\n"
            "            continue\n"
            "        for p in fdir.rglob('*'):\n"
            "            if p.is_file():\n"
            "                zf.write(p, f'{folder}/{p.relative_to(fdir).as_posix()}')\n\n"
            "print('Exported:', out_zip, round(out_zip.stat().st_size / 1024**2, 2), 'MB')\n"
            "if not Path('/kaggle/working').exists():\n"
            "    from google.colab import files\n"
            "    files.download(str(out_zip))"
        ),
    ]
    out_path = OUT_DIR / "01_StudyMate_GPU_Full_Training.ipynb"
    out_path.write_text(json.dumps(make_notebook(cells), indent=2), encoding="utf-8")
    return out_path


def build_custom_trocr_notebook() -> Path:
    cells = [
        md_cell(
            "# AI-Powered StudyMate — Optional Custom Handwritten Notes TrOCR Adaptation\n\n"
            "**Policy:** Pretrained `microsoft/trocr-small-handwritten` (`CER = 0.0293` on IAM) is retained for standard handwriting.\n"
            "Run this notebook **only after** your team populates `D:\\StudyMateData\\custom\\annotation_candidates\\handwritten_lines_candidates.jsonl` "
            "(with `verified: true` transcriptions from team notebook photos)."
        ),
        code_cell(
            "!pip -q install -U transformers peft accelerate sentencepiece\n"
            "import json, random\n"
            "from pathlib import Path\n"
            "print('Upload your verified handwritten lines archive (custom_hw.zip) before running adaptation.')"
        ),
        code_cell(
            "# Placeholder runner template — once custom_hw.zip is extracted to WORK_ROOT/custom_hw:\n"
            "# Freeze DeiT vision encoder and adapt decoder LoRA r=8 on writer_1..writer_3, evaluating on held-out writer_4!\n"
            "print('Ready for team handwritten notebook lines (300-500 lines recommended).')"
        ),
    ]
    out_path = OUT_DIR / "02_StudyMate_Custom_Handwritten_TrOCR_Optional.ipynb"
    out_path.write_text(json.dumps(make_notebook(cells), indent=2), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    p1 = build_gpu_training_notebook()
    p2 = build_custom_trocr_notebook()
    print("Generated notebooks:", p1, p2)
