# Implementation Plan: AI-Powered StudyMate

**Project Title:** *AI-Powered StudyMate: An Agentic System for Intelligent Study Material Organization*  
**Primary Source:** [StudyMate_Synopsis.docx](file:///e:/edi%20studymate/docs/StudyMate_Synopsis.docx) (VIT, Dept. of Computer Science, TY_CS-G, Group `CS_G15`, AY 2026–2027, Semester 5, Internal Guide: Prof. Nagaraju Bogiri)  
**Team Members (Group `CS_G15`):** Aditya Badrivishal Loya, Satyajeet Dattaji Mali, Siddhi Sunil Mali, Nikita Hrishikesh Mandke  
**Status:** Phase 1 Approved & Executing *(Phase 2 dataset downloads and model training remain gated on explicit approval)*

---

## 1. Synopsis Alignment, Revisions & Design Principles

### 1.1 Core Requirements & Synopsis Integrity
This plan preserves every objective, module (A–H), safety guardrail, ethical principle, and 5-agent workflow specified in [StudyMate_Synopsis.docx](file:///e:/edi%20studymate/docs/StudyMate_Synopsis.docx), while incorporating all 14 project constraints:

- **100% Free, Open-Source, CPU-First with Optional GPU Support:** No paid LLM APIs. All models are selected to train and run locally on the inspected Windows CPU environment using transfer learning, LoRA/PEFT, and partial layer freezing (no training large DL models from scratch), while retaining identical script support (`--device cuda`) for Google Colab, Kaggle, or lab GPUs.
- **Default Local Databases:** **SQLite 3 (WAL mode)** + **ChromaDB (persistent local storage)** as default databases; **PostgreSQL + Docker** retained strictly as an optional later integration via SQLAlchemy/Alembic.
- **Prioritized Subject Scope + Generalization:** Custom academic dataset creation initially prioritizes 7 Computer Engineering subjects (**DAA, CN, WT, EH, OS, DBMS, DSA**), while supporting arbitrary newly uploaded subjects and syllabi via dynamic semantic matching.
- **Strict Separation of Learning Metrics:** Material availability/syllabus coverage, student study completion, and student mastery are tracked and modeled as **three distinct metrics** (uploaded notes never imply completed study or mastery).
- **Functional End-to-End First:** Working ingestion $\rightarrow$ organization $\rightarrow$ deduplication $\rightarrow$ syllabus mapping $\rightarrow$ planning $\rightarrow$ quiz $\rightarrow$ progress tracking $\rightarrow$ grounded RAG Q&A takes precedence over advanced UI polish or optional optimizations.

### 1.2 Conflicts Resolved Between Synopsis & Revised Plan

| Aspect | Synopsis Text | Revised Plan Resolution |
| :--- | :--- | :--- |
| **AI/LLM API Services** | Cost table mentions *"AI/LLM API services"*. | Replaced entirely by locally fine-tuned open-weight models (`flan-t5-small`, `bge-small-en-v1.5`, `distilbert-base-uncased`, `trocr-small-handwritten`, `XGBoost`). |
| **Cloud Infrastructure** | Cost table mentions *"Cloud infrastructure"*. | Local Windows execution on SQLite + ChromaDB; PostgreSQL + Docker deferred as optional later integration. |
| **Predefined Syllabus** | Component diagram shows *"Predefined Syllabus"*. | Supports both preloaded CS templates (DAA, CN, WT, EH, OS, DBMS, DSA) and **arbitrary user-uploaded syllabi** parsed dynamically. |
| **Phased Formats/Agents** | Sustainability section suggests adding DOCX/Handwritten/extra agents later. | All **8 core modules (A–H)** and **5 agents** are delivered in the core end-to-end system; advanced UI/quantization come after end-to-end verification. |
| **"To Be Measured" Metrics** | Synopsis comparison table leaves memory/efficiency *"To be measured"*. | Concrete Phase 10 profiling captures actual peak RAM, CPU latency, embedding cache hit savings, and duplicate storage saved. |

---

## 2. Inspected System Specifications & Impact on Training/Inference

### 2.1 Verified Local Hardware & Software Audit
*(Inspected directly on the target Windows workstation on 2026-12-05)*

| Component | Observed Specification | Operational Impact & Constraint |
| :--- | :--- | :--- |
| **Operating System** | Windows 11 (`Windows-11-10.0.26300-SP0`, `AMD64`) | Native Windows paths, PowerShell workflows, SQLite WAL & ChromaDB local storage. |
| **Processor (CPU)** | `13th Gen Intel(R) Core(TM) i7-1355U` (12 logical cores) | Solid modern CPU for multi-threaded PyTorch/XGBoost (`torch.set_num_threads(8)`), but no CUDA acceleration. |
| **GPU** | `Intel(R) Iris(R) Xe Graphics` (integrated); **`nvidia-smi` not found** | **No NVIDIA CUDA GPU.** All training & inference must run on **CPU** with small batch sizes, frozen backbones/LoRA, and pilot timing checks. |
| **Memory (RAM)** | **15.69 GB total** (`~3.78 GB` free under typical desktop load; ~6–8 GB usable when closing heavy apps) | **Strict memory ceiling.** Models cannot all stay resident unquantized simultaneously. Use lightweight models (`flan-t5-small` instead of `base`), sequential training, and lazy/quantized inference. |
| **Drive `C:\`** | 148.78 GB total — **`0.13 GB` free (CRITICAL)** | **`C:\` is full.** Strictly prohibit placing `.venv`, `pip` cache, HuggingFace `HF_HOME`, `TORCH_HOME`, datasets, or DBs on `C:\`. |
| **Drive `D:\`** | 219.14 GB total — **`125.78 GB` free** | **Designated data & cache drive:** `HF_HOME=D:\StudyMateCache\huggingface`, `PIP_CACHE_DIR=D:\StudyMateCache\pip`, raw/processed datasets, model checkpoints, Tesseract binary (`D:\Tools\Tesseract-OCR`). |
| **Drive `E:\`** | 85.55 GB total — **`44.85 GB` free** (`e:\edi studymate`) | **Designated workspace drive:** Source code, `.venv` (~3–4 GB), SQLite DB, ChromaDB persistence, evaluation artifacts. |
| **Python & Packages** | `Python 3.13.3` & `Python 3.10.11` installed globally. | **Do not modify global Python.** Provision an isolated **Python 3.11** runtime on `D:\Tools\Python311` + project `.venv` on `E:\edi studymate\.venv` for verified ML wheel compatibility (`torch`, `chromadb`, `transformers`, `peft`, `onnxruntime`). |
| **Other Tools** | `Node.js v24.18.1`, `npm 11.16.0`, `Git 2.56.1`, `Docker 29.8.2`; **`tesseract` binary NOT found** | Install Tesseract OCR 5.x Windows binary onto `D:\Tools\Tesseract-OCR` (and leverage already-installed `rapidocr-onnxruntime` as a CPU-fast printed OCR comparison/fallback). Docker only used optionally later. |

### 2.2 Revised CPU-Realistic Compute Strategy (No Cloud GPU Assumed)
1. **Model Sizing Adjusted for `i7-1355U` CPU & ~6–8 GB Usable RAM:**
   - Switch primary generative backbone from `flan-t5-base` (248M) to **`google/flan-t5-small` (~77M–80M params, Apache 2.0)** with **PEFT LoRA** (`r=8`, `q,v` projections $\approx 0.35\text{M}$ trainable params). Cuts CPU training time ~3× and RAM footprint to ~400–600 MB.
   - Use **`microsoft/trocr-small-handwritten` (~62M params, MIT)** with the **DeiT vision encoder frozen** (pre-extract or freeze encoder weights) and fine-tune/LoRA only the lightweight text decoder on focused line subsets.
   - Use **`distilbert/distilbert-base-uncased` (~67M params, Apache 2.0)** with bottom 4 transformer layers frozen (training top 2 layers + classification head).
   - Use **`BAAI/bge-small-en-v1.5` (~33.4M params, MIT)** with `max_seq_length=256`, `batch_size=8`, and optional LoRA/top-layer tuning.
   - Use **`XGBoost`** (Modules E & G initial) and compact **`GRU-DKT`** (~100K params, Module G Phase-2) which train natively on CPU in seconds to minutes.
2. **Mandatory Pilot Training Runs Before Full-Scale Training:**
   - Every trainable model runs a **small pilot (200–1,000 samples, 1 epoch)** first on the local CPU to measure exact `seconds/step`, peak RSS RAM (`psutil`), gradient stability, and dataset compatibility before launching full-scale training.
3. **Runtime Memory Management (Inference):**
   - Keep resident in FastAPI: `bge-small-en-v1.5` (~130 MB) + `distilbert` (~260 MB) + `flan-t5-small` + LoRA adapters (~450 MB) + `XGBoost` (<5 MB) $\approx$ **~0.9–1.2 GB**.
   - **Lazy-load `trocr-small-handwritten` (~500 MB)** only when a document contains handwritten/low-confidence scanned regions, and release/LRU-evict when idle.
   - Apply PyTorch `torch.quantization.quantize_dynamic(..., dtype=torch.qint8)` or `onnxruntime` (already installed `1.29.0`) *after* end-to-end baseline validation (Phase 9/10).

---

## 3. Final Technology Stack

| Layer | Default Local Stack | Optional Later Integration | Justification |
| :--- | :--- | :--- | :--- |
| **Frontend** | React 18 + Vite + TypeScript + Tailwind CSS + Recharts | — | Node `v24.18.1` already installed; fast local builds; Recharts handles mastery, syllabus, and training loss plots. |
| **Backend** | Python (3.13 or 3.11 `.venv` on `E:\`) + FastAPI + Uvicorn + Pydantic v2 | — | Async API, background task execution, native PyTorch/LangGraph host. |
| **Relational DB** | **SQLite 3 (WAL mode)** + SQLAlchemy 2.0 + Alembic | **PostgreSQL 16 via Docker Compose** | Zero-setup local file DB (`E:\edi studymate\data\studymate.db`), clean Alembic migration path to Postgres later. |
| **Vector DB** | **ChromaDB (Persistent Local Client)** | FAISS index benchmark (ablation) | Zero external server on Windows; native `user_id`/`subject_id`/`doc_id` metadata filtering. |
| **Agent Orchestration** | **LangGraph + LangChain-Core** | — | Cyclic stateful workflows, conditional routing, `SqliteSaver` persistent checkpoints, HITL `interrupt()`. |
| **ML & Explainability** | Scikit-learn + XGBoost + SHAP | — | CPU-fast tabular modeling + explainable study-priority attributions. |
| **Deep Learning** | PyTorch (CPU) + Transformers + PEFT + Sentence-Transformers | ONNX Runtime INT8 | Standard open-source fine-tuning & parameter-efficient LoRA adapters. |
| **Document & OCR** | PyMuPDF (`fitz`) + `python-pptx` + `python-docx` + OpenCV + Tesseract 5 (`D:\Tools`) / `rapidocr-onnxruntime` + `trocr-small-handwritten` | — | Covers PDF, PPTX, DOCX, scanned docs, images, and handwritten notes. |

---

## 4. Detailed Architecture & Data Flow

### 4.1 End-to-End System Architecture

```mermaid
flowchart TD
    UI["React + Tailwind + Recharts UI"] -->|JWT + REST| API["FastAPI Backend + Security & Upload Validator"]
    API --> DocProc["Module A: PyMuPDF / PPTX / DOCX + OpenCV + Tesseract/RapidOCR + TrOCR-small"]
    DocProc -->|SHA-256 + Chunks + Page/Slide/Section Refs| LG["LangGraph Multi-Agent Orchestrator (SqliteSaver)"]

    LG --> AgOrg["1. Material Organization Agent (DistilBERT + Module C Duplicate Check)"]
    AgOrg -->|Exact/Semantic Dup?| HITL["User Confirmation Interrupt (Keep/Merge/Discard)"]
    AgOrg -->|Vectors + Tenant Metadata| Chroma["ChromaDB (Local Persistent)"]
    AgOrg -->|Organized Records| SQLite["SQLite WAL DB"]

    AgOrg --> AgSyl["2. Syllabus Mapping Agent (Syllabus Parser + BGE-small)"]
    AgSyl -->|Coverage % & Missing Topics| SQLite
    AgSyl -->|Coverage Update Event| AgPlan["3. Personalized Study Planner Agent (XGBoost + SM-2)"]

    AgPlan -->|Prioritized Schedule| SQLite
    AgQuiz["4. Quiz Generation Agent (FLAN-T5-small + quiz_gen LoRA)"] <-->|Grounded Context| Chroma
    AgProg["5. Progress Tracking Agent (XGBoost -> GRU-DKT)"] -->|Mastery & Weak Topics| AgPlan
    AgProg -->|Calibrated Difficulty & Weak Topics| AgQuiz

    RAG["Module H: Hybrid Retriever + FLAN-T5-small (rag_qa LoRA) + Abstention Gate"] <-->|User-Isolated Chunks| Chroma
    RAG -->|Verified Page/Slide/Sec Citations| UI
```

### 4.2 Orthogonal Student Learning Metrics (Requirement 5)
The system strictly separates **three distinct metrics** in both the database (`syllabus_topics`, `study_tasks`, `topic_mastery`) and the UI:

1. **Material Availability & Syllabus Coverage (`material_coverage_pct`):**
   - *Meaning:* How thoroughly the student's uploaded notes/textbooks cover the syllabus topics (`Covered`, `Partially Covered`, `Missing`).
   - *Source:* Syllabus Mapping Agent (Module D) + supporting chunk citations.
   - *Rule:* Uploading 100% of textbooks gives `100% Material Coverage`, **`0% Study Completion`**, and **`Unknown / Not Assessed` Mastery** until sufficient quiz/assessment data is recorded.
2. **Student Study Completion (`study_completion_pct`):**
   - *Meaning:* Fraction of planned study blocks, reading assignments, or flashcard decks actively marked completed by the student.
   - *Source:* `study_tasks` completion logs and reading/flashcard activity timestamps.
3. **Student Mastery (`mastery_score` $\in [0, 1]$):**
   - *Meaning:* Estimated probability that the student can answer topic questions correctly right now (accounting for quiz accuracy, question difficulty, and time decay).
   - *Source:* Progress Tracking Agent (Module G — XGBoost initially, GRU-DKT after validation).

---

## 5. Actionable Dataset Acquisition & Labeling Plan (Requirement 4)

All datasets are downloaded strictly to **`D:\StudyMateData\`** (never `C:\`). Non-commercial academic licenses (`cc-by-nc-*`, IAM) are explicitly documented and honored (no commercial deployment).

### 5.1 Public Datasets Registry & Acquisition Details

| Mod | Dataset & Source URL | Verified License | Size & Split | Schema (Inputs $\rightarrow$ Labels) | Download Method |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A** | [**`Teklia/IAM-line`**](https://huggingface.co/datasets/Teklia/IAM-line) | HF: `mit` *(Orig IAM: Non-commercial academic research)* | 10,373 lines (6,482 train / 976 val / 2,915 test) | `image` (PIL) $\rightarrow$ `text` (string) | `datasets.load_dataset("Teklia/IAM-line")` |
| **B** | [**`cais/mmlu`**](https://huggingface.co/datasets/cais/mmlu) (`college_computer_science`, `computer_security`, `machine_learning`, `high_school_computer_science`, `electrical_engineering`, `college_mathematics`, `conceptual_physics`) | `MIT` | ~150k aux + ~14k eval across 57 subjects (subset ~15k CS/STEM rows) | `question`, `choices`, `subject` $\rightarrow$ subject class | `datasets.load_dataset("cais/mmlu", "<subset>")` |
| **B** | [**`ccdv/arxiv-classification`**](https://huggingface.co/datasets/ccdv/arxiv-classification) | Open arXiv research metadata/text | ~33k docs (~23k train / 5k val / 5k test, 11 STEM classes; ~2 GB — stream/sample!) | `text` $\rightarrow$ `label` (11 classes) | `datasets.load_dataset("ccdv/arxiv-classification", streaming=True)` (sample 5k balanced rows to save disk/CPU) |
| **C** | [**`sentence-transformers/stsb`**](https://huggingface.co/datasets/sentence-transformers/stsb) | `Apache 2.0` | ~8.63k pairs (`train`, `validation`, `test`) | `sentence1`, `sentence2` $\rightarrow$ `score` (`0.0–1.0`) | `datasets.load_dataset("sentence-transformers/stsb")` |
| **C** | [**`google-research-datasets/paws`**](https://huggingface.co/datasets/google-research-datasets/paws) (`labeled_final`) | Google Research open data terms | ~49.4k train / 8k val / 8k test (sample ~10k balanced pairs for CPU) | `sentence1`, `sentence2` $\rightarrow$ `label` (`0`/`1`) | `datasets.load_dataset("google-research-datasets/paws", "labeled_final")` |
| **D,H** | [**`allenai/scifact`**](https://huggingface.co/datasets/allenai/scifact) (`claims` + `corpus`) | `cc-by-nc-2.0` (Non-commercial) | 1,261 train / 450 val / 300 test claims + ~5.1k abstracts | `claim` $\leftrightarrow$ `evidence_doc_id`, `abstract` | `datasets.load_dataset("allenai/scifact", "claims")` & `"corpus"` |
| **F,H** | [**`allenai/sciq`**](https://huggingface.co/datasets/allenai/sciq) | `cc-by-nc-3.0` (Non-commercial) | 13,679 rows (11,679 train / 1,000 val / 1,000 test) | `support`, `question` $\rightarrow$ `correct_answer`, `distractor1..3` | `datasets.load_dataset("allenai/sciq")` |
| **F,H** | [**`rajpurkar/squad_v2`**](https://huggingface.co/datasets/rajpurkar/squad_v2) | `cc-by-sa-4.0` | 130,319 train / 11,873 val (~33% unanswerable; sample ~8k balanced for CPU) | `context`, `question` $\rightarrow$ `answers` (or empty = unanswerable) | `datasets.load_dataset("rajpurkar/squad_v2")` |
| **G** | [**OULAD (UCI ID 349)**](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset) | `CC BY 4.0` | 32,593 students, 7 courses, assessment & VLE CSVs (~100 MB) | `id_student`, `code_module`, `date_submitted`, `score`, VLE clicks $\rightarrow$ `score >= 40` / pass | `ucimlrepo` (`id=349`) or direct ZIP from UCI/Open University |
| **G** | **ASSISTments 2009 / FoundationalASSIST** | `CC-BY-NC-4.0` (Non-commercial) | 100k–1M+ interaction rows (use subset of ~50k interactions / 1k students for CPU) | `(user_id, skill_id, attempt_count, ms_first_response)` $\rightarrow$ `correct` (`0`/`1`) | Hugging Face / OSF CSV download |

### 5.2 Prioritized Computer Engineering Custom Dataset & Manual Team Tasks (Requirement 3 & 4)
Initially prioritize **7 core Computer Engineering subjects**:
1. **DAA** — Design and Analysis of Algorithms
2. **CN** — Computer Networks
3. **WT** — Web Technologies
4. **EH** — Ethical Hacking / Cyber Security
5. **OS** — Operating Systems
6. **DBMS** — Database Management Systems
7. **DSA** — Data Structures and Algorithms

**Automated-First Curation + Manual Verification Tasks (Stored in `D:\StudyMateData\custom\` with JSON/CSV schemas):**
Phase 2 will provide automated extraction, chunking, and candidate-labeling scripts first; team members perform targeted manual verification only where human judgment is strictly required:

| Custom Dataset | Target Size | Schema & Labeling Rules | Manual Team Work Required |
| :--- | :--- | :--- | :--- |
| **1. Handwritten CS Notebook Lines** (Module A eval/adapt) | 300–500 line images | `{image_path, writer_id, subject, ground_truth_text}`. Split strictly by `writer_id` (3 team members train/adapt, 1 held-out writer test). | Write genuine CS notes (DAA recurrences, OS scheduling, SQL/DBMS notes) on ruled & plain paper, photograph with phones under varied lighting, crop lines, transcribe exact ground truth. |
| **2. CS Academic Material Corpus** (Module B) | ~700–1,000 chunks across 7 subjects | `{doc_id, chunk_id, text, subject_label (DAA/CN/WT/EH/OS/DBMS/DSA/Other), material_type (Notes/Slides/Textbook/QuestionBank)}`. Group-split by `doc_id`. | Collect **open-license/team-authored** notes & OER resources (e.g., MIT OCW, NPTEL open transcripts, OpenStax, team lecture notes — *respecting copyright*), parse into chunks, verify labels with 2-annotator agreement. |
| **3. Academic Near-Duplicate Pairs** (Module C) | ~400–500 pairs | `{pair_id, cluster_id, text_a, text_b, dup_label (0=distinct, 1=partial_overlap, 2=semantic_dup)}`. Split by `cluster_id`. | Create realistic pairs: same concept across PPT slides vs lecture notes (`2`), overlapping unit summaries (`1`), and tricky hard negatives like *Prim's vs Kruskal's* or *TCP vs UDP* (`0`). |
| **4. CS Syllabus-to-Chunk Mapping Set** (Module D) | 7 core CS syllabi + 3–5 extra syllabi (~1,500 triplets) | `{syllabus_id, subject, unit, topic_title, chunk_id, chunk_text, relevance (0=missing, 1=partial, 2=covered)}`. **Split by subject** (e.g. train on 5 CS subjects, val on `DBMS`, test on unseen `OS` & `CN`!). | Collect/digitize official VIT CS syllabi (`DAA, CN, WT, EH, OS, DBMS, DSA` + 3 extra subjects), extract topic trees, manually label chunk relevance with inter-annotator Cohen's $\kappa \ge 0.75$. |
| **5. Unanswerable RAG Trap Queries** (Module H) | 300 queries | `{query_id, subject, question, retrieved_context, answerable (bool), expected_citation_or_abstain}`. | Write out-of-context & tricky near-miss questions (e.g., asking about *B+ Tree deletion* when only *AVL Trees* are uploaded) to test strict abstention. |
| **6. Human-Ranked Study Planning Scenarios** (Module E real-world validation) | 20 realistic exam scenarios | `{scenario_id, student_state_json, human_priority_ranking, usefulness_rating}`. | Team + 5–10 peer CS students rank topic study order given realistic exam dates, low quiz scores, and coverage gaps; used to validate XGBoost vs rule-based scheduler. |

---

## 6. Model Training, Pilot Runs & Evaluation Strategy (Modules A–H)

> **Integrity Guarantee (Requirements 8, 10, 11):** No accuracy, F1, CER, or AUC numbers are pre-claimed or fabricated. Fine-tuning is never assumed to automatically outperform baselines; every module runs a **small pilot**, logs **real training loss curves**, evaluates against an explicit **baseline**, and persists versioned checkpoints + JSON reports.

### 6.1 Mandatory Pilot Protocol (Before Any Full Training Run)
For every module (A–H), execute `--mode pilot`:
- **Sample Size:** 200–1,000 rows (`1–2` epochs).
- **Checks:** (1) Schema & label distribution verified, (2) Zero ID/document/student/writer leakage across splits, (3) Overall training and validation loss/metric trends show healthy convergence (without requiring strict step-by-step monotonicity), (4) Peak RAM via `psutil` $< 6\text{ GB}$, (5) Measured `sec/sample` extrapolates full training duration (and compares local CPU vs optional Colab/Kaggle GPU).

### 6.2 Module-by-Module Model & Training Specification

#### Module A: Document Processing & Hybrid OCR
- **Approach:** Deterministic structural extraction (`PyMuPDF` for PDFs with page numbers, `python-pptx` for slide numbers, `python-docx` for section headings) + OpenCV preprocessing (deskew, CLAHE, adaptive thresholding) + hybrid OCR router:
  - Printed/scanned pages: **Tesseract 5** (`D:\Tools\Tesseract-OCR`) benchmarked alongside **`rapidocr-onnxruntime`** (already installed).
  - Handwritten blocks/lines (detected via low printed-OCR confidence + stroke variance): **Fine-tuned `microsoft/trocr-small-handwritten`** (~62M params, MIT).
- **CPU-Feasible Training:** Freeze DeiT vision encoder; fine-tune text decoder (or LoRA `r=8` on decoder attention) on `Teklia/IAM-line` subset (pilot: 300 lines; full: 2,500–4,000 writer-disjoint lines) + team handwritten adaptation split. `AdamW` (`lr=5e-5`), batch `4`, grad accum `4`, `max_length=64`, `3–5` epochs.
- **Evaluation:** CER, WER, latency/line vs Tesseract-only & un-tuned TrOCR-small baselines on IAM test + held-out team writer test set.

#### Module B: Intelligent Material Organization Agent
- **Approach:** Fine-tuned **`distilbert/distilbert-base-uncased`** (~67M params, Apache 2.0) predicting `(Subject, Material_Type)` over `DAA/CN/WT/EH/OS/DBMS/DSA/Other`, combined with **dynamic zero-shot `bge-small` matching** against any newly uploaded syllabus's unit/topic tree.
- **CPU-Feasible Training:** Freeze bottom 4 layers, train top 2 layers + classification heads on sampled `cais/mmlu` CS/STEM + `arxiv-classification` + custom CS corpus (`doc_id` group-split). `max_length=192`, `batch_size=8`, `lr=2e-5`, `3` epochs (pilot: 500 chunks).
- **Baseline & Metrics:** TF-IDF + `LinearSVC` / `LogisticRegression`. Metrics: Accuracy, Macro-F1, Per-subject Confusion Matrix, ECE.

#### Module C, D, H (Shared vs. Task-Specific Embeddings): `BAAI/bge-small-en-v1.5`
- **Model:** `BAAI/bge-small-en-v1.5` (~33.4M params, MIT, 384-d).
- **Independent Evaluation & Negative Transfer Policy (Requirement 8):**
  1. Benchmark **off-the-shelf `bge-small-en-v1.5`** independently on all 3 validation sets:
     - **Task C (Duplicates):** `stsb` + `paws` + custom CS note pairs (Spearman $\rho$, ROC-AUC, F1).
     - **Task D (Syllabus Mapping):** `scifact` + unseen-subject CS syllabus triplets (3-class Macro-F1, Recall@5, Coverage % MAE).
     - **Task H (RAG Retrieval):** `scifact` + `sciq` + CS QA pairs (Recall@5, Recall@10, MRR@10).
  2. Run **joint contrastive fine-tuning** (`MultipleNegativesRankingLoss` + `CosineSimilarityLoss`, `max_seq_length=256`, `batch_size=8`, pilot 500 pairs $\rightarrow$ full ~12k–15k pairs).
  3. **Decision Gate:** Re-evaluate all 3 tasks independently. **If joint tuning degrades any task by $>1.5\%$ compared to single-task or base `bge-small`, decouple immediately** using lightweight task-specific LoRA adapters or separate 130 MB task checkpoints (storage on `D:\` easily accommodates this).

#### Module E: Personalized Study Planner Agent
- **Approach:** Compare **Original Rule-Based Scheduler** (EDF + weighted coverage/mastery formula) vs **`XGBoost` (`XGBRegressor` / `rank:pairwise`)** + deterministic constraint solver (daily hour cap + SM-2 spaced revision intervals).
- **Synthetic vs. Real Data Distinction (Requirement 6):**
  - *Synthetic Training Set (~5,000 rows):* Generated by an explicit, documented schedule simulator modeling exam urgency, forgetting decay, mastery gap, prerequisite weights, and syllabus coverage (with realistic noise), group-split by simulated student ID.
  - *Real Student Validation:* Evaluated on the **20 human-ranked CS scenarios** + live in-app student usefulness feedback (`1–5` rating & task-completion adherence), reported in a completely separate table from synthetic CV metrics.
- **Metrics:** NDCG@5, Spearman $\rho$, RMSE, constraint violation rate (must be `0%`), and human preference rate vs rule-based scheduler.

#### Module F & H (Generator): `google/flan-t5-small` + Dual PEFT LoRA Adapters
- **Model:** **`google/flan-t5-small`** (~77M–80M params, Apache 2.0) chosen for local `i7-1355U` CPU feasibility (~3× faster & lighter than `flan-t5-base`, which remains an optional ablation if time permits).
- **Adapter 1 (`quiz_gen` LoRA, `r=8`):** Fine-tuned on sampled `allenai/sciq` (train split) + answerable `squad_v2` + ~300 formatted flashcard JSON targets. Input includes difficulty tag (`easy|medium|hard`) and source chunk. Guardrail validates JSON schema, non-duplicate distractors, and source overlap.
- **Adapter 2 (`rag_qa` LoRA, `r=8`):** Fine-tuned on sampled `rajpurkar/squad_v2` (both answerable and unanswerable splits!) + `allenai/sciq` + custom CS abstention traps. Prompt enforces strict formatting: cite `[Filename, p. X]` / `[Filename, Slide Y]` / `[Filename, Sec. Z]` or output exact abstention: *"Relevant information not found in the uploaded resources."*
- **CPU Pilot & Training:** Pilot 200 samples (`1` epoch, `max_source=320`, `max_target=96`, `batch_size=2`, `grad_accum=8`). Scale to ~3k–5k high-signal samples over 2–3 epochs based on measured pilot throughput.
- **Baselines & Metrics:** Compare against zero-shot `flan-t5-small` and (for QA) `BM25 + deepset/roberta-base-squad2`. Metrics: ROUGE-L, BERTScore, JSON Validity %, Citation Verification Rate (every cited ref verified in retrieved context + lexical/NLI claim support), Abstention Precision/Recall/F1, and human educator rubric (1–5).

#### Module G: Progress Tracking Agent (Cold-Start & Unseen Topics — Requirement 7)
- **Stage 1 (Initial Practical Model — `XGBoost` Classifier):**
  - Trained on OULAD + ASSISTments subset using **topic-agnostic & temporal features** (`prior_student_accuracy`, `topic_rolling_accuracy`, `difficulty_level`, `attempt_number_on_topic`, `days_since_last_attempt`, `cumulative_attempts`, `material_coverage_pct`) — **no hardcoded topic IDs**, enabling instant generalization to any unseen academic topic!
  - **Cold-Start Handling:** When a student has $<3$ quiz attempts on a topic (or $<5$ total), apply a calibrated Bayesian prior blended with diagnostic difficulty and display an explicit *"Low-data estimate (complete a diagnostic quiz to calibrate)"* indicator.
- **Stage 2 (Validation-Gated `GRU-DKT`):**
  - Train a compact PyTorch `GRU-DKT` (~100K params) conditioned on **384-d `bge-small` topic title embeddings** (instead of fixed one-hot skill IDs) so it also transfers to unseen topics.
  - Integrate `GRU-DKT` into production **only after** verifying on student-disjoint & course-disjoint OULAD/ASSISTments test splits that it improves or complements `XGBoost` on ROC-AUC and Brier calibration score.

### 6.3 Validation-Driven Threshold Calibration & Citation Verification (Requirement 9)
No heuristic magic numbers are left uncalibrated:
- **Duplicate Thresholds ($\tau_{\text{dup}}, \tau_{\text{partial}}$):** Swept on validation pairs (`stsb`/`paws`/custom CS) to maximize F1 while keeping hard-negative FPR $< 5\%$.
- **Syllabus Mapping Thresholds ($\tau_{\text{mid}}, \tau_{\text{high}}$):** Grid-searched on the validation CS subject (`DBMS`) to maximize 3-class (`Missing / Partial / Covered`) Macro-F1.
- **RAG Abstention Threshold ($\tau_{\text{ret}}$):** Calibrated on validation answerable vs unanswerable queries (`squad_v2` val + CS traps) to balance Abstention Recall and Answer Coverage.
- **Mastery Weak-Topic Threshold ($\tau_{\text{weak}}$):** Calibrated via validation risk/ROC curve on OULAD/ASSISTments failure prediction.
- **Format-Aware Citation Verifier:** Post-generation verifier extracts `[ref]` markers, confirms each `doc_id` and `page`/`slide`/`section` exists in the top-$K$ retrieved chunks, and checks semantic/token overlap between the generated claim and the cited chunk before returning the response.

---

## 7. Multi-Agent Collaboration Architecture (LangGraph)

### 7.1 Concrete Multi-Agent Graph & Feedback Loops (Requirement 13)
All 5 agents share a typed `StudyMateState` persisted via LangGraph's `SqliteSaver` checkpointer (`agent_runs` + checkpoints table):

```mermaid
stateDiagram-v2
    [*] --> MaterialOrgAgent: Upload Material (Modules A & C)
    MaterialOrgAgent --> DuplicateInterrupt: Semantic/Partial Dup >= calibrated threshold
    DuplicateInterrupt --> MaterialOrgAgent: User Resolves (Keep/Merge)
    DuplicateInterrupt --> [*]: User Discards
    MaterialOrgAgent --> SyllabusMappingAgent: Classified & Indexed in ChromaDB

    SyllabusMappingAgent --> StudyPlannerAgent: Coverage Delta >= calibrated delta OR Missing Core Topic
    SyllabusMappingAgent --> [*]: No Plan Change Needed

    [*] --> ProgressTrackingAgent: Quiz Submitted or Study Task Logged
    ProgressTrackingAgent --> StudyPlannerAgent: Mastery < weak_threshold OR Mastery Improved
    ProgressTrackingAgent --> QuizGenAgent: Weak Topic Detected -> Target & Calibrate Difficulty
    StudyPlannerAgent --> [*]
    QuizGenAgent --> [*]
```

- **Actual Collaboration Evidence:**
  - **Material Org $\rightarrow$ Syllabus Mapper:** Passes newly indexed chunk IDs and predicted subject so only affected syllabi are re-scored.
  - **Syllabus Mapper $\rightarrow$ Study Planner:** Emits `TopicCoverageEvent` (material coverage % only) when new material unlocks previously missing syllabus topics.
  - **Progress Tracker $\rightarrow$ Study Planner & Quiz Generator:** Emits `MasteryUpdateEvent` after every quiz attempt; Study Planner reprioritizes weak topics while Quiz Generator lowers/raises difficulty and targets weak concepts.
  - **Dashboard Traceability:** Every LangGraph node execution logs `(thread_id, agent_name, inputs_summary, decision, output_events, latency_ms, timestamp)` into `agent_runs`, viewable in the **Agent Activity** page alongside the **Model Training & Evaluation Dashboard** (reading real `eval_reports/*.json` & loss CSVs).

---

## 8. Database, API, Security & Project Structure

### 8.1 Local Storage Layout (Protecting `C:\`)
- `E:\edi studymate\` — Git repo, `.venv`, backend, frontend, `docs/implementation_plan.md`, `data/studymate.db` (SQLite WAL), `data/chroma/` (ChromaDB), `data/uploads/` (UUID-named validated uploads).
- `D:\StudyMateCache\` — `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`.
- `D:\StudyMateData\` — Downloaded public datasets, custom CS dataset, pilot & full training logs (`logs/`), model checkpoints & LoRA adapters (`checkpoints/`), evaluation JSONs (`eval_reports/`).
- `D:\Tools\Tesseract-OCR\` — Tesseract 5 Windows binary.

### 8.2 Key Relational Tables (SQLite Default, PostgreSQL-Compatible SQLAlchemy)
`users`, `subjects`, `syllabi`, `syllabus_topics` (stores `material_coverage_status` & `material_coverage_score`), `documents`, `document_chunks` (stores `page_num`, `slide_num`, `section_title`, `chroma_id`), `duplicate_groups`, `topic_mappings`, `study_plans`, `study_tasks` (tracks `study_completion` separately + `priority_explanation`), `quizzes`, `quiz_questions`, `quiz_attempts`, `topic_mastery` (tracks `mastery_score` separately + `is_cold_start`), `chat_sessions`, `chat_messages` (`citations_json`, `abstained`, `ai_generated_label`), `agent_runs`, `model_registry` (`model_name`, `version`, `split_info`, `baseline_metrics_json`, `trained_metrics_json`, `loss_curve_path`, `checkpoint_path`).

### 8.3 Security & Safety Guardrails
- **Auth & Tenant Isolation:** `bcrypt` (already installed) + JWT tokens; every SQL query, file read, and ChromaDB query enforces `user_id == current_user.id`.
- **Upload Safety:** Magic-byte validation, 50 MB size limit, ZIP-bomb ratio check for `.pptx`/`.docx`, safe raster/text extraction in `PyMuPDF`, UUID filename storage.
- **Prompt Injection Defense:** Strip control delimiters from extracted text; wrap retrieved chunks inside `<context doc_id="..." ref="...">...</context>`; enforce context-only system prompt in `flan-t5-small`; run post-generation citation & grounding verifier; display explicit **AI-Generated** badge and *"Relevant information not found in the uploaded resources"* on low confidence.

---

## 9. Phase-Wise Task Checklist, Timeline & 4-Member Work Distribution (Requirement 12)

### 9.1 Team Role Allocation (Group `CS_G15` — Roles `M1`–`M4`)
*(Roles kept as `M1`–`M4` for now; individual member assignments will be finalized later)*:
- **M1 — Lead System Architect, LangGraph & Backend Core:** Project config, `D:\`/`E:\` env setup, FastAPI, SQLite/Alembic, JWT auth, security middleware, LangGraph `StateGraph` & checkpointer, Material Org & Syllabus agents.
- **M2 — Document Intelligence, OCR & Classification Lead:** PyMuPDF/PPTX/DOCX/OpenCV pipeline, Tesseract/RapidOCR + TrOCR-small pilot/training, DistilBERT classifier, custom handwritten & CS corpus curation.
- **M3 — Embeddings, Deduplication, Syllabus Mapping & RAG Lead:** Shared `bge-small-en-v1.5` training & independent 3-task evaluation, ChromaDB service, Module C dedup, Module D syllabus mapper, Module F/H `flan-t5-small` LoRAs & citation verifier.
- **M4 — Adaptive ML (Planner & DKT) & Frontend Lead:** XGBoost study planner + simulator + human scenario validation, XGBoost/GRU-DKT progress tracker, React + Tailwind + Recharts UI (including Agent & Model Evaluation dashboards).

### 9.2 Phase-Wise Checklist & Acceptance Criteria

| Phase | Concrete Tasks Checklist | Owner(s) | Est. Effort | Dependencies | Acceptance Criteria |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Env, DB & Architecture Freeze** | Configure `D:\` caches & `E:\` `.venv` (check Py 3.13 wheels or `D:\Tools\Python311`); install Tesseract to `D:\Tools`; freeze SQLite schema, ChromaDB metadata, OpenAPI spec & LangGraph state contract; scaffold repo. | M1 (all review) | 1 week | Approval of this plan | `.venv` resolves all core libs on `E:\`/`D:\`; `C:\` untouched; Alembic `init` creates SQLite WAL DB; unit test passes. |
| **2. Dataset Acquisition & Manual Curation** | Download verified public datasets to `D:\StudyMateData\`; collect 7 CS syllabi (`DAA, CN, WT, EH, OS, DBMS, DSA`) + 3–5 extra; gather/author OER chunks; photograph & transcribe 300–500 handwritten lines; annotate ~1,500 syllabus triplets, 400 dup pairs, 300 QA traps, 20 planner scenarios; generate leakage-free splits. | M2, M3, M4 (shared manual labeling) | 1.5 weeks | Phase 1 | Split scripts run reproducibly; zero `doc_id`/`student_id`/`writer_id` leakage verified by script; all licenses documented. |
| **3. Pilot Training & Full Model Training** | Run CPU pilots (200–1k samples) for A, B, C/D/H, E, F, G; log throughput & RAM; execute full CPU training; compare against baselines; calibrate validation thresholds; check BGE-small negative transfer; export real loss curves, checkpoints & JSON eval reports. | M2 (A,B), M3 (C,D,F,H), M4 (E,G) | 2.5 weeks | Phase 2 | Every model has reproducible train/eval scripts, actual training logs/loss curves, baseline comparison, and versioned checkpoint in `D:\StudyMateData\checkpoints\`. |
| **4. Document Processing & Hybrid OCR** | Implement `doc_processor` (PDF/PPTX/DOCX/Img), page/slide/section ref tracker, OpenCV preproc, Tesseract/RapidOCR + lazy-loaded TrOCR-small router, chunker, SHA-256 hash. | M2, M1 | 1 week | Phase 3 (A) | Extracts accurate text + format-specific refs across all 6 formats; handwritten lines route to TrOCR-small cleanly. |
| **5. Embeddings, ChromaDB & Grounded RAG** | Implement ChromaDB persistent client w/ `user_id` isolation, Module C duplicate detector, Module D syllabus coverage scorer, hybrid BM25+BGE RAG, `flan-t5-small` LoRA inference, prompt-injection & citation verifiers. | M3 | 1 week | Phases 3, 4 | Grounded answers cite valid pages/slides/sections; unanswerable traps trigger exact abstention message. |
| **6. LangGraph Multi-Agent Orchestration** | Implement `StudyMateState`, 5 collaborating agent nodes, conditional routing, HITL duplicate `interrupt()`, Syllabus$\rightarrow$Planner & Progress$\rightarrow$Planner/Quiz feedback loops, `agent_runs` trace persistence. | M1, M3, M4 | 1.5 weeks | Phases 3, 5 | Cyclic workflows & HITL pause/resume pass integration tests; `agent_runs` records every step & inter-agent message. |
| **7. FastAPI Backend & Auth** | Implement JWT auth, magic-byte/ZIP-bomb upload guard, all `/api/v1` endpoints, async background ingestion worker, cascading delete (`SQLite` + `ChromaDB` + disk), `/models/registry` reading real eval JSONs. | M1, M4 | 1.5 weeks | Phase 6 | Swagger API functional; tenant isolation verified by cross-user security tests; no blocking uploads. |
| **8. React Frontend (End-to-End MVP)** | Build Auth (w/ consent), Dashboard (3 distinct metrics), Library + Duplicate Modal, Syllabus Coverage + Evidence, Planner Calendar, Quizzes/Flashcards, RAG Chat (w/ citations & abstention banner), Analytics, Agent Trace Viewer, Model Eval Dashboard. | M4, M2 | 2 weeks | Phase 7 | All pages wired to live FastAPI endpoints; zero mock/placeholder data; Model Dashboard displays real loss curves & metrics. |
| **9. End-to-End Integration & Memory Profiling** | Test complete student journey locally on Windows; verify peak RAM $\le 6\text{ GB}$ usable headroom; apply lazy-loading & optional ONNX/INT8 quantization if latency exceeds targets. | All | 1 week | Phase 8 | Full 8-module, 5-agent scenario passes without OOM or SQLite lock errors on the target `i7-1355U` laptop. |
| **10. Evaluation, Ablations & Student Pilot** | Run automated benchmark suite, ablations (joint vs task-specific BGE, rule vs XGBoost planner, XGBoost vs GRU-DKT, zero-shot vs LoRA FLAN-T5), memory/storage benchmarks, and 5–10 student pilot usefulness study. | All | 1 week | Phase 9 | Complete honest evaluation report filling all metrics & synopsis *"To be measured"* cells. |
| **11. Documentation & Optional Packaging** | Final project report (VIT FF No. 180 format), user guide, reproducible setup scripts (`setup_env.ps1`), optional PostgreSQL/Docker Compose profile, final demo. | All | 1 week | Phase 10 | Clean setup instructions verified; final submission ready. |

---

## 10. Phase 1 Progress Log & Phase 2 Gating

Phase 1 execution, commands, dependencies, configuration changes, errors, and smoke test results are tracked in [phase1_setup_log.md](file:///e:/edi%20studymate/docs/phase1_setup_log.md). Phase 2 (dataset downloads, automated extraction/candidate-labeling scripts, and model training) will begin **only after explicit user approval**.
