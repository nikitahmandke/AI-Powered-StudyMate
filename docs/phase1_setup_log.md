# Phase 1 Progress Checklist & Setup Log

**Project:** AI-Powered StudyMate (`CS_G15`)  
**Phase:** Phase 1 — Environment Setup, Scaffolding, Dependency Verification, DB Init & Contracts  
**Completion Date:** 2026-12-06  
**Gating:** Phase 2 (dataset downloads, automated extraction/labeling scripts, and model training) has **NOT** started and awaits explicit user approval.

---

## 1. Phase 1 Task Checklist

- [x] **Disk-space & environment preflight check** (`C:\`, `D:\`, `E:\`, existing Python/Node/Git/Docker/Tesseract).
- [x] **Updated implementation plan** saved at [implementation_plan.md](file:///e:/edi%20studymate/docs/implementation_plan.md).
- [x] **Isolated `D:\` caches & tools provisioned** (`D:\StudyMateCache\*`, `D:\StudyMateData\*`, `D:\Tools\uv`, `D:\Tools\Python\cpython-3.11.18`, `D:\Tools\Tesseract-OCR`).
- [x] **Isolated Python 3.11.18 `.venv` created on `E:\edi studymate\.venv`** without modifying global Python `3.13.3` or `3.10.11`.
- [x] **Core ML, backend, OCR, vector DB & LangGraph dependencies verified & installed** (156 Python packages + 174 frontend npm packages).
- [x] **Repository scaffolding & architecture contracts** created (`backend/`, `frontend/`, `ml_pipeline/`, `scripts/`).
- [x] **SQLite WAL & Alembic initial schema** (`8f80d5da465c_phase1_initial_schema.py`, 18 tables) + **ChromaDB** persistent store initialized.
- [x] **Phase 1 smoke tests & Vite build** executed and verified passing (`7/7` pytest passed; `tsc -b && vite build` succeeded).

---

## 2. Disk Space Audit (Before vs. After Phase 1)

| Drive | Preflight Free Space | Post-Phase-1 Free Space | Usage Assignment |
| :--- | :--- | :--- | :--- |
| `C:\` | `0.292 GB` *(later `9.523 GB` freed externally by host/user)* | `8.872 GB` | Untouched by project caches/venvs (`PIP_CACHE_DIR`, `UV_CACHE_DIR`, `HF_HOME`, `TORCH_HOME`, `TEMP`, `npm_config_cache` all mapped to `D:\`). |
| `D:\` | `125.775 GB` | `121.318 GB` | `D:\StudyMateCache\*`, `D:\StudyMateData\*`, `D:\Tools\uv`, `D:\Tools\Python`, `D:\Tools\Tesseract-OCR`, `D:\StudyMateCache\temp`. |
| `E:\` | `44.852 GB` | `42.539 GB` | Workspace (`E:\edi studymate`), `.venv`, `data/studymate.db`, `data/chroma/`, `frontend/node_modules/`. |

---

## 3. Commands Executed & Key Configuration Changes

1. **Preflight & Hardware/Software Check:**
   - Inspected drives via Python `shutil.disk_usage`, CPU (`13th Gen Intel(R) Core(TM) i7-1355U`, 12 logical cores), RAM (`15.69 GB` total), GPU (`Intel(R) Iris(R) Xe Graphics`, no NVIDIA CUDA GPU), Python `3.13.3` & `3.10.11`, Node `v24.18.1`, npm `11.16.0`, Git `2.56.1`, Docker `29.8.2`.
2. **Tooling Provisioning on `D:\` & `.venv` on `E:\`:**
   - Downloaded `uv 0.13.13` to `D:\Tools\uv\uv.exe`.
   - Downloaded `cpython-3.11.18+20261201-x86_64-pc-windows-msvc-install_only_stripped.tar.gz` via `curl.exe` and extracted via `tar.exe` into `D:\Tools\Python\cpython-3.11.18`.
   - Created isolated venv: `uv venv "E:\edi studymate\.venv" --python D:\Tools\Python\cpython-3.11.18\python\python.exe --seed`.
   - Downloaded `tesseract-ocr-w64-setup-5.4.0.20240606.exe` (`50,175,248` bytes) and extracted portably via official 7-Zip `7z.exe` (`7z2606-x64.msi` unpacked via `msiexec /a`) into `D:\Tools\Tesseract-OCR\`. Verified `tesseract v5.4.0.20240606` and `tessdata\eng.traineddata`.
3. **Dependency Installation:**
   - Ran dry-run check and installed 156 packages into `E:\edi studymate\.venv` via:
     `uv pip install --python "E:\edi studymate\.venv\Scripts\python.exe" --extra-index-url "https://download.pytorch.org/whl/cpu" --index-strategy unsafe-best-match "torch>=2.4.0,<2.7.0" -r "E:\edi studymate\backend\requirements.txt"`
   - Verified global Python `3.13.3` remained unmodified (`global_torch: None`, `global_langgraph: None`).
   - Installed 174 frontend npm packages with `npm_config_cache=D:\StudyMateCache\npm` and ran `npm run build`.
4. **Database & Contract Initialization:**
   - Configured [.env](file:///e:/edi%20studymate/.env) and [config.py](file:///e:/edi%20studymate/backend/app/core/config.py) to bind `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `TEMP`, and `TESSERACT_CMD` to `D:\` and SQLite/ChromaDB to `E:\`.
   - Generated Alembic initial migration [8f80d5da465c_phase1_initial_schema.py](file:///e:/edi%20studymate/backend/alembic/versions/8f80d5da465c_phase1_initial_schema.py) and ran `alembic upgrade head`.

---

## 4. Verified Installed Versions (Selected Core Packages)

| Component | Version | Notes |
| :--- | :--- | :--- |
| Python (`.venv`) | `3.11.18` | Isolated on `D:\Tools\Python\cpython-3.11.18` + `E:\edi studymate\.venv` |
| `torch` | `2.6.0+cpu` | CPU wheel (`cuda: False`); Colab/Kaggle CUDA supported via `--device auto` |
| `transformers` / `peft` / `accelerate` | `4.57.6` / `0.22.0` / `1.16.0` | `peft` emits FutureWarning recommending `transformers >= 5.6` in future v1.0 |
| `sentence-transformers` / `datasets` | `3.4.1` / `3.6.0` | Ready for Phase 2/3 |
| `xgboost` / `scikit-learn` / `onnxruntime` | `2.1.4` / `1.9.1` / `1.32.0` | CPU ML & ONNX ready |
| `chromadb` / `sqlalchemy` / `alembic` | `0.6.3` / `2.0.59` / `1.20.1` | SQLite WAL + ChromaDB PersistentClient |
| `langgraph` / `langgraph-checkpoint-sqlite` | `0.6.11` / `2.0.11` | Persistent 5-agent state graph |
| `fastapi` / `pydantic` / `uvicorn` | `0.165.1` / `2.14.4` / `0.55.0` | API + OpenAPI contracts |
| `pymupdf` / `python-docx` / `python-pptx` / `opencv-python` | `1.28.2` / `1.2.0` / `1.0.2` / `5.1.0.95` | Document extraction & image preproc |
| `pytesseract` / `Tesseract OCR` / `rapidocr-onnxruntime` | `0.3.13` / `5.4.0.20240606` / `1.4.4` | OCR verified (`D:\Tools\Tesseract-OCR\tesseract.exe`) |

---

## 5. Errors Encountered & Resolutions

1. **`uv python install 3.11` stalled during streaming extraction on Windows (`task-74`, `task-128`):**
   - *Cause:* `uv`'s streaming tar unpack hung in `.temp` on `releases.astral.sh` transfer.
   - *Fix:* Cancelled stalled task, downloaded the `.tar.gz` explicitly with `curl.exe --retry 3`, unpacked with Windows `tar.exe`, and created `.venv` pointing to `D:\Tools\Python\cpython-3.11.18\python\python.exe`.
2. **Tesseract NSIS silent installer (`tesseract-ocr-w64-setup-5.4.0.20240606.exe /S`) timed out after 120s (`task-148`):**
   - *Cause:* NSIS installer blocked in non-interactive background session.
   - *Fix:* Unpacked official 7-Zip MSI (`7z2606-x64.msi`) via `msiexec /a` and extracted the Tesseract NSIS package cleanly into `D:\Tools\Tesseract-OCR\` using `7z.exe` (0 registry/Start-Menu clutter on `C:\`).
3. **`alembic` `KeyError: 'qualname'` (`task-199`):**
   - *Cause:* `[logger_sqlalchemy]` and `[logger_alembic]` sections in `backend/alembic.ini` omitted `qualname`.
   - *Fix:* Added `qualname = sqlalchemy.engine` and `qualname = alembic`; re-ran `alembic revision --autogenerate` and `alembic upgrade head` successfully.
4. **LangGraph `InvalidUpdateError` on `hop_count` during parallel fan-out (`task-199`):**
   - *Cause:* `progress_tracking_agent` routes concurrently to both `quiz_generation_agent` and `study_planner_agent` in one superstep, causing two writes to a non-annotated `LastValue` `hop_count` channel.
   - *Fix:* Changed `hop_count` in [state.py](file:///e:/edi%20studymate/backend/app/agents/state.py) to `Annotated[int, operator.add]` and updated nodes in [graph.py](file:///e:/edi%20studymate/backend/app/agents/graph.py) to emit delta `1`. Re-ran `pytest` — all 7 tests passed.

---

## 6. Verification Results

- **Backend Pytest Smoke Suite (`backend/tests/test_phase1_smoke.py`):** **7 passed in 3.97s**
  - `test_environment_paths_avoid_c_drive` — PASSED
  - `test_sqlite_wal_and_schema_tables` — PASSED (verified `wal` mode + all 18 ORM tables)
  - `test_mastery_starts_unknown_not_assessed` — PASSED (verified nullable `mastery_score` + separate `material_coverage_score` & `study_completion_pct`)
  - `test_chromadb_tenant_isolation` — PASSED (verified `user_id` isolation across documents)
  - `test_langgraph_5_agent_flows` — PASSED (verified both ingestion->syllabus->planner & assessment->progress->quiz+planner flows)
  - `test_langgraph_sqlite_checkpointer` — PASSED (verified `SqliteSaver` persistence & state recovery)
  - `test_fastapi_health_endpoint` — PASSED (verified `/health` returns `200`, `sqlite`, `wal`, `tesseract_available: true`)
- **Frontend Build (`tsc -b && vite build`):** **PASSED** in `2.33s` (`dist/index.html`, CSS, JS emitted).
- **Non-fatal Warnings Observed (for tracking):**
  - `recharts@2.15.4` npm deprecation notice (suggests v3 upgrade later if desired).
  - `chromadb 0.6.3` Pydantic `model_fields` deprecation warnings; `peft 0.22.0` notice regarding `transformers < 5.6`; `PyMuPDF` `fitz` deprecation notice (`import pymupdf` preferred in Phase 4).
