# AI-Powered StudyMate

**An Agentic System for Intelligent Study Material Organization**

AI-Powered StudyMate is a full-stack academic study management workspace combining local Machine Learning, Deep Learning, Retrieval-Augmented Generation (RAG), multimodal document/lecture ingestion, and a five-agent **LangGraph** orchestration workflow. All AI inference runs locally without mandatory paid or external generative AI APIs.

---

## Architecture Overview

```text
React + TypeScript + Tailwind UI (frontend/)
        │  REST + SSE (Bearer Auth)
        ▼
FastAPI Backend (backend/app/)
  ├── 5 Collaborating LangGraph Agents (backend/app/agents/)
  │     ├── Intelligent Material Organization Agent
  │     ├── Syllabus Mapping Agent
  │     ├── Personalized Study Planner Agent
  │     ├── Quiz Generation Agent
  │     └── Progress Tracking Agent
  ├── Core Services (backend/app/services/)
  │     ├── Hybrid OCR & Document Processing (PyMuPDF, python-pptx, python-docx, RapidOCR, Tesseract, TrOCR)
  │     ├── Multimodal Lecture Processing (YouTube captions/SRT/VTT, faster-whisper INT8, Helsinki-NLP opus-mt-hi-en)
  │     ├── BGE-small Embeddings, Deduplication & Dynamic Syllabus Mapping
  │     ├── Hybrid Dense + BM25 Grounded RAG + Citation Verification
  │     ├── 2-Stage FLAN-T5 Quiz & 5-Mode Smart Revision Workspace
  │     └── XGBoost Priority Study Planner & Stage-1 Mastery Tracking
  └── Persistence
        ├── SQLite WAL + Alembic Migrations (backend/alembic/)
        └── ChromaDB User-Isolated Vector Store
```

---

## Core AI/ML Modules

| Module | Task | Approach / Model |
|---|---|---|
| **A — Document & OCR** | PDF, PPTX, DOCX, TXT & handwritten notebook extraction | PyMuPDF + OpenCV preprocessing + Tesseract + RapidOCR + `microsoft/trocr-small-handwritten` |
| **B — Material Organization** | Classify notes/lectures into academic domain categories | Fine-tuned `distilbert-base-uncased` |
| **C — Duplicate Detection** | Exact SHA-256 + semantic redundancy w/ HITL confirmation | Fine-tuned `BAAI/bge-small-en-v1.5` LoRA |
| **D — Syllabus Mapping** | Subject → Unit → Main Topic → Subtopic extraction & coverage | Dynamic `BGE-small` semantic + lexical matching |
| **E — Study Planner** | Topic priority & SM-2 spaced repetition schedule | Trained `XGBoost` ranking (`module_e_planner_full_v1`) |
| **F — Quiz & Smart Revision** | MCQs, short/descriptive Q&A, flashcards, keywords, summaries, Mermaid diagrams | Fine-tuned `google/flan-t5-small` (`quiz_gen` LoRA, 2-stage decoding) |
| **G — Progress Tracking** | Assessment-only mastery (`not_assessed` / `weak` / `developing` / `mastered`) | Stage-1 `XGBoost` (+ optional Stage-2 `GRU-DKT`) |
| **H — Grounded RAG Q&A** | Multi-part citations (`Slide N`, `p. N`, `@ MM:SS`) & abstention | Hybrid `BGE-small` + `BM25` + `flan-t5-small` (`rag_qa` LoRA) |
| **I — Lecture Audio/Video & Translation** | Local CPU lecture transcription & Hindi/Hinglish normalization | `faster-whisper` (CPU INT8) + FFmpeg + `Helsinki-NLP/opus-mt-hi-en` |

---

## Tech Stack

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, Mermaid, Lucide Icons
- **Backend:** Python 3.11, FastAPI, Uvicorn, SQLAlchemy 2, Alembic, PyJWT, bcrypt
- **AI / ML & Orchestration:** PyTorch, Hugging Face Transformers, PEFT (LoRA), Sentence-Transformers, XGBoost, Scikit-learn, RapidOCR (`onnxruntime`), `faster-whisper`, LangGraph (`langgraph-checkpoint-sqlite`), ChromaDB, Rank-BM25

---

## Prerequisites

1. **Python 3.11** (recommended for ML dependency compatibility)
2. **Node.js 18+** & **npm**
3. **Tesseract OCR** ([UB-Mannheim Windows installer](https://github.com/UB-Mannheim/tesseract/wiki) or OS package manager)
4. **FFmpeg** (automatically provided in Python via `imageio-ffmpeg`, or system `ffmpeg` on `PATH`)
5. ~4–6 GB free disk space for Python packages, cached Hugging Face / Whisper weights, and local checkpoints

---

## Installation Instructions (Any Laptop / Teammate Setup)

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPO_URL>
cd AI-Powered-StudyMate
```

### 2. Configure Environment Paths (`.env`)

Copy the portable template and edit paths to match any drive on your laptop:

```bash
# Windows PowerShell
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Generate a fresh JWT secret key and replace `SECRET_KEY` inside `.env`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Key configurable variables in `.env` (no need to use `D:` or `E:` drives unless desired):

- `DATA_ROOT`, `UPLOAD_DIR`, `SQLITE_DB_PATH`, `CHROMA_PERSIST_DIR`: Workspace database & uploads (defaults to `./data/...`)
- `ML_DATA_ROOT`: Folder holding trained checkpoints and logs (defaults to `./ml_data`)
- `ML_CACHE_ROOT`, `HF_HOME`, `TORCH_HOME`, `TEMP_DIR`: Model download caches (defaults to `./ml_cache`)
- `TESSERACT_CMD`: Path to `tesseract` executable (e.g., `tesseract` on Linux/macOS or `C:/Program Files/Tesseract-OCR/tesseract.exe` / `D:/Tools/Tesseract-OCR/tesseract.exe` on Windows)

### 3. Create Python 3.11 Virtual Environment & Install Backend Dependencies

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

```bash
# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Model Checkpoints & Weights Setup

Model weights and datasets are excluded from Git for repository hygiene. Teammates have two options:

### Option A — Import Shared Team Checkpoints Archive

1. Obtain the team's exported checkpoint archive (`studymate_trained_checkpoints.zip`) separately via Drive/shared link.
2. Extract it into your configured `ML_DATA_ROOT` (so `<ML_DATA_ROOT>/checkpoints/...` contains `module_b_distilbert_full_v1`, `module_cdh_bge_lora_full_v1`, `module_e_planner_full_v1`, `flant5_small_quiz_gen_full_v1`, `flant5_small_rag_qa_full_v1`, `module_g_progress_full_v1`, etc.), or import using:
   ```bash
   python ml_pipeline/colab_kaggle/import_cloud_checkpoints.py
   ```
3. Ensure `<ML_DATA_ROOT>/checkpoints/best_models_manifest.json` exists. You can copy and customize paths from [ml_pipeline/configs/best_models_manifest.template.json](ml_pipeline/configs/best_models_manifest.template.json).

### Option B — Retrain Checkpoints on Google Colab / Kaggle GPU

Run the reproducible notebooks in [ml_pipeline/colab_kaggle/](ml_pipeline/colab_kaggle/README_COLAB_KAGGLE.md):

1. `ml_pipeline/datasets/prepare_public_datasets.py` to prepare public datasets.
2. Run `ml_pipeline/colab_kaggle/01_StudyMate_GPU_Full_Training.ipynb` on Colab/Kaggle GPU.
3. Run `ml_pipeline/select_best_checkpoints.py` to generate `best_models_manifest.json`.

### Pretrained Cache Auto-Downloads

On first use of the respective feature, Hugging Face (`HF_HOME`), `faster-whisper` (`<ML_CACHE_ROOT>/whisper`), and `Helsinki-NLP/opus-mt-hi-en` automatically download required weights into your configured `ML_CACHE_ROOT`. Pretrained bases used:
- `BAAI/bge-small-en-v1.5`
- `google/flan-t5-small`
- `distilbert/distilbert-base-uncased`
- `microsoft/trocr-small-handwritten`
- `Helsinki-NLP/opus-mt-hi-en`
- `faster-whisper-base` (INT8 CPU)

---

## Database Migrations

Run Alembic migrations from `backend/` before starting the backend on a fresh environment or after pulling schema updates:

```bash
cd backend
alembic upgrade head
cd ..
```

---

## Startup & Shutdown

### Windows Quick Scripts

Start both Backend (`http://127.0.0.1:8000`, Swagger at `/docs`) and Frontend (`http://127.0.0.1:5173`):

```powershell
# PowerShell
.\scripts\start_studymate.ps1

# Or Command Prompt / Explorer
scripts\start_studymate.bat
```

Stop all running StudyMate backend/frontend processes cleanly:

```powershell
.\scripts\stop_studymate.ps1
# or scripts\stop_studymate.bat
```

*(Note: `scripts/start_studymate.ps1` uses `D:\StudyMateCache` defaults when present; cross-platform or custom-drive setups can run the manual commands below.)*

### Cross-Platform / Custom Path Manual Commands

**Terminal 1 — Backend (`http://127.0.0.1:8000`):**
```bash
cd backend
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Frontend (`http://127.0.0.1:5173`):**
```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## Verification Tests

Run targeted smoke tests after setup:

```bash
# Backend Phase 1 & Phase 10B smoke checks
pytest backend/tests/test_phase1_smoke.py backend/tests/test_phase10b_smoke.py -v

# Frontend production type-check & bundle
cd frontend
npm run build
```

---

## Project Layout

- `backend/app/` — FastAPI routes, SQLAlchemy models, ChromaDB client, 5 LangGraph agents, AI/ML services
- `backend/alembic/` — Reversible SQLite/PostgreSQL schema migrations
- `backend/tests/` — Automated API, agent, RAG, OCR, and regression tests
- `frontend/src/` — React + TypeScript student workspace UI
- `ml_pipeline/` — Dataset preparation, Colab notebooks, PyTorch/PEFT/XGBoost training & evaluation scripts, SVG chart generators
- `scripts/` — Windows startup, shutdown, and environment setup helpers
- `docs/` — Implementation plans, benchmark reports, figures, and progress trackers
