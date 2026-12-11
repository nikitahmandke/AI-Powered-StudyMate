# StudyMate — Phase 10B: Audit & Implementation Plan (Handwritten Notes, YouTube Transcripts & Local Audio/Video Extraction)

**Project:** AI-Powered StudyMate (`CS_G15`)  
**Phase:** Phase 10B — Batch 1 (Audit, Architecture & Planning Only)  
**Hardware Baseline:** Intel Core `i7-1355U` (10 cores / 12 logical processors, CPU-only), `16 GB` RAM (`~1.0–1.2 GB` RSS during NLP/RAG inference)  
**Storage Snapshot:** `C:\` `7.69 GB` free (keep untouched), `D:\` `124.21 GB` free (caches, checkpoints, datasets), `E:\` `39.33 GB` free (workspace, `.venv`, uploads)  
**Gate:** Phase 11 & automatic training remain gated pending explicit approval.

---

## 1. Current Phase 10A Verification Status & Unresolved Gaps

Inspection of the database (`E:\edi studymate\data\studymate.db`), backend/frontend code, and latest execution logs confirms:

### Verified Completed Phase 10A Functionality
- **Real Ethical Hacking (`EH`) Material Coverage:** User's `EH Syllabus.docx` now reflects hierarchical units and uploaded materials including newly added `Unit 3 EH (2).pptx` (`68.46%` mapped coverage, `coverage_dirty=False`).
- **Real-Material Evaluation (`eval_batch9_real_materials.py`):** Achieved **12/12 accuracy** on 9 supported Unit I/II Ethical Hacking questions + 3 unsupported/out-of-scope abstentions (`SQL Injection prevention`, `XSS`, `Keynesian multiplier`), at `1013.5 MB` process RSS.
- **Backend Automated Regression (`test_phase1`–`test_phase10a`):** **28/28 tests passed** in `214.35s`, including sidebar boilerplate removal, table extraction, and full unseen-subject (`DBMS`) generalization (hierarchical syllabus, grounded RAG, abstention, daily-capped planner, MCQ/paraphrase grading, Smart Revision flashcards, SM-2 review without mastery inflation).
- **Frontend Production Build:** Clean `tsc -b && vite build` (`0` TypeScript errors) with Student Navigation + collapsed `Advanced / Research` (`Agent Activity`, `Model Performance`) + Student Dashboard.

### Unresolved Phase 10A Items Identified Before Phase 10B
1. **Playwright Live E2E Selector Drift (`task-2201`):** [playwright_e2e_verify.py](file:///e:/edi%20studymate/backend/tests/playwright_e2e_verify.py) passed Step `[1/10]` (Dashboard & collapsed Research nav) and timed out on Step `[2/10]` waiting for old placeholder `"Subject Name (e.g., Operating Systems)"`, because Batch 2 updated [SyllabusPage.tsx](file:///e:/edi%20studymate/frontend/src/pages/SyllabusPage.tsx#L297-L306) to `"Subject Name (e.g., Ethical Hacking)"` / `"Code (EH)"`. Consequently, live E2E `[2/10..10/10]` and post-Phase-10A screenshot capture did not complete.
2. **Alembic vs. Runtime Migration Sync:** Batch 2 and Batch 6 added columns (`syllabi.raw_text`, `coverage_dirty`, `coverage_cached_at`, `syllabus_topics.parent_topic_id`, `node_level`, `order_index`, `mapping_evidence_json`, `study_hours_est`) and tables (`revision_artifacts`, `flashcard_reviews`) via `ensure_schema_migrations()` in [session.py](file:///e:/edi%20studymate/backend/app/db/session.py), while `backend/alembic/versions/` still stops at Phase 7 (`2b9b706031de`). Needs a unified catching-up Alembic revision alongside Phase 10B columns.
3. **Final Phase 10A Report & `PROGRESS.md` Entry:** `docs/phase10a_correction_report.md` and Phase 10A `PROGRESS.md` update were queued behind the Playwright screenshot run. *(Recommendation: update Playwright placeholders & capture Phase 10A verification before or alongside Batch 2.)*

---

## 2. Codebase Audit: Reusable Components vs. Required Phase 10B Extensions

| Existing Component | What Exists & Can Be Reused | Phase 10B Gaps / Required Changes |
| :--- | :--- | :--- |
| [ocr_router.py](file:///e:/edi%20studymate/backend/app/services/ocr_router.py) | OpenCV CLAHE, Tesseract 5 (`D:\Tools\Tesseract-OCR\tesseract.exe`), lazy-loaded `microsoft/trocr-small-handwritten` (IAM test CER `0.0895`, val CER `0.0293`). | No illumination/shadow normalization, deskew, or perspective warp; fixed Otsu global threshold fails uneven phone photos; `line_crops[:40]` silently drops lines `>40`; no multi-block reading order; returns hardcoded `78.0` / `40.0` confidence instead of TrOCR token log-probs. |
| [doc_processor.py](file:///e:/edi%20studymate/backend/app/services/doc_processor.py) & [text_chunker.py](file:///e:/edi%20studymate/backend/app/services/text_chunker.py) | Native/mixed/scanned PDF, PPTX, DOCX, TXT, Image extractors; soft-hyphen cleaning; directive neutralization; chunking. | Needs multi-image handwritten batch/PDF handling with per-page OCR metadata; timestamp-aware chunking (`start_sec`, `end_sec`) preserving sentence/topic coherence across `.srt`, `.vtt`, YouTube, and Whisper transcripts. |
| [file_validator.py](file:///e:/edi%20studymate/backend/app/services/file_validator.py) | Magic-byte checks, ZIP-bomb guards, SHA-256 hashing (`50 MB` limit). | Allow `.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.ogg`, `.mkv`, `.srt`, `.vtt` with magic-byte validation (`ID3`/`RIFF WAVE`/`ftyp`/`EBML`/`OggS`) and separate media cap (`250 MB` configurable). |
| [models.py](file:///e:/edi%20studymate/backend/app/db/models.py) & [chroma_client.py](file:///e:/edi%20studymate/backend/app/db/chroma_client.py) | `Document`, `DocumentChunk`, strict tenant-isolated ChromaDB metadata (`user_id`, `doc_id`, `subject_id`, `ref_label`, etc.). | Add nullable metadata columns on `Document` (`source_url`, `external_id`, `media_duration_sec`, `transcript_language`, `transcript_source`, `preview_meta_json`) and `DocumentChunk` (`start_sec`, `end_sec`, `source_modality`, `ocr_confidence`) + additive Alembic migration. |
| [job_manager.py](file:///e:/edi%20studymate/backend/app/services/job_manager.py) | `BackgroundJob` SQLite tracking + SSE streaming (`max_workers=2`). | Add cooperative cancellation flag + `POST /jobs/{id}/cancel` and `POST /jobs/{id}/retry` + incremental % updates during multi-page OCR and Whisper segmentation. |
| Downstream AI Modules & 5 Agents | `ingestion_pipeline.py`, `classifier_service.py`, `duplicate_service.py`, `syllabus_service.py`, `rag_service.py`, `quiz_service.py`, `revision_service.py`, `planner_service.py`, `progress_service.py`, LangGraph 5 agents. | **Zero rewrites needed:** once handwritten notes & transcripts emit clean `DocumentChunk` rows with rich `ref_label`s (`Image p. N`, `mm:ss–mm:ss`, `Slide Visual @ mm:ss`), all 5 agents, RAG citations, Quizzes, Smart Revision, Planner, and Progress automatically support them. Only citation link rendering needs URL/timestamp pass-through. |
| [MaterialsPage.tsx](file:///e:/edi%20studymate/frontend/src/pages/MaterialsPage.tsx) | Single upload form, SSE live bar, HITL duplicate Keep/Merge/Discard. | Redesign input section into 4 tabs (**Upload Documents**, **Handwritten Notes**, **YouTube Lecture**, **Audio/Video Lecture**), add Subject/Unit/Topic selectors, image & extracted-text preview + editable OCR save/reindex modal, job Cancel/Retry controls. |

---

## 3. Dependency, Tooling & Storage Plan

All libraries will be installed inside `E:\edi studymate\.venv` (`E:\` has `39.33 GB` free) with `PIP_CACHE_DIR=D:\StudyMateCache\pip` and `HF_HOME=D:\StudyMateCache\huggingface` (`D:\` has `124.21 GB` free). **`C:\` will not store models or caches.**

| Package / Binary | Purpose | License | Est. Disk Footprint |
| :--- | :--- | :--- | :---: |
| `faster-whisper>=1.1.0` + `ctranslate2` | CPU INT8 Whisper speech recognition (`tiny`/`base`/`small`) | MIT | ~120 MB (`.venv`) |
| `youtube-transcript-api>=0.6.3` | Compliant public YouTube caption retrieval (no auth/DRM bypass) | MIT | <2 MB (`.venv`) |
| `imageio-ffmpeg>=0.5.1` | Self-contained static `ffmpeg.exe` binary on `E:\` for audio extraction & scene frames | BSD-2 | ~75 MB (`.venv`) |
| `faster-whisper-base` & `faster-whisper-small` weights (`D:\StudyMateCache`) | Lazy-loaded local ASR models (`int8` quantized) | MIT | ~75 MB + ~245 MB (`D:\`) |
| Optional Module I Eval Subset (`D:\StudyMateData\raw\module_i\`) | `FLEURS en_in/hi_in` + `LibriSpeech` tiny dev slice | Apache-2.0 / CC BY 4.0 | ~450–600 MB (`D:\`) |
| **Total Estimated New Footprint** | | | **~1.0–1.1 GB** across `D:\` + `E:\` |

*(No external paid AI APIs and no `yt-dlp` restricted stream bypassing will be added.)*

---

## 4. Batch-by-Batch Technical Plan (Batches 2–8)

### Batch 2 — Handwritten Notes Extraction & OCR Correction Workflow
1. **Preprocessing Pipeline (`ocr_router.py`):**
   - **Shadow & Uneven-Lighting Normalization:** Divide luminance by large Gaussian background (`blur_bg`) before CLAHE contrast stretch so phone photos under shadows remain clean.
   - **Deskew & Perspective Warp:** Optional largest-quadrilateral page contour detection (`cv2.approxPolyDP` with area `>35%` of frame) + four-point warp; fallback to Hough/minimum-area bounding-box deskew (`|angle| <= 20°`).
   - **Block + Line Reading-Order Segmentation (`segment_handwritten_layout`):** Morphological dilation joins horizontally aligned words without merging vertical lines; XY-cut / column-first sorting reconstructs reading order; removes `40`-line hard cap (processes pages batched in chunks of 8 lines with cooperative cancellation check).
   - **Mixed Printed vs. Handwritten Routing:** Inspect local stroke variance & Tesseract high-confidence regions vs TrOCR-small lines cleanly.
   - **Real Token Probability Confidence:** Run `model.generate(..., output_scores=True, return_dict_in_generate=True)` to compute geometric-mean softmax token confidence (`0–100`), replacing hardcoded `78.0`. Threshold calibrated to highlight `< 60%` lines as `[Low Confidence]` warnings.
2. **Multi-Page & Batch Handwritten Inputs:**
   - Support multi-image batch upload (merging pages cleanly into a single multi-page `handwritten_notes` `Document` with `page_number = 1..N`) and multi-page scanned PDFs (`200+ DPI` render + layout preprocessing).
3. **Interactive Review, Edit & Reindex API (`documents.py` + `MaterialsPage.tsx`):**
   - `GET /api/v1/documents/{id}/pages/{page_number}/image` — secure tenant-isolated original page preview image.
   - `GET /api/v1/documents/{id}/extracted-text` — page-wise editable chunks & OCR confidence metadata.
   - `PATCH /api/v1/documents/{id}/extracted-text` — updates edited text in SQLite, cleanly deletes stale ChromaDB vectors + `TopicMapping` links, re-runs embedding + DistilBERT + Syllabus coverage dirty/refresh.

### Batch 3 — Compliant YouTube Lecture Import
1. **Compliant Acquisition (`youtube_service.py`):**
   - Parse video ID across `youtube.com/watch?v=...`, `youtu.be/...`, `youtube.com/shorts/...`.
   - Query public metadata cleanly via `https://www.youtube.com/oembed?url=...&format=json` (title, author) + available caption track languages via `youtube-transcript-api` (`list_transcripts`).
   - **Zero bypass:** If captions are disabled, private, age-gated, or missing, return an explicit structured error (`transcript_unavailable`) directing the UI to show the 3 built-in fallbacks: **(a) Upload `.srt`/`.vtt`**, **(b) Paste transcript**, or **(c) Upload authorized local audio/video**.
2. **Transcript Cleaning & Timestamp-Aware Chunking:**
   - Merge micro-captions (2–4s fragments) into coherent semantic chunks (`~180–280` tokens, respecting sentence breaks while preserving exact `start_sec` and `end_sec`), deduplicating overlapping rolling-caption repeats.
   - Deduplication check matches exact `external_id` (`video_id`) + SHA-256 of cleaned transcript text (`409` or HITL duplicate prompt if already imported!).
3. **Endpoints:** `POST /api/v1/materials/youtube/preview`, `POST /api/v1/materials/youtube/import`, `POST /api/v1/materials/transcript/import` (file `.srt`/`.vtt` or pasted text).

### Batch 4 — Module I: Local Audio/Video Transcription (`faster-whisper` CPU INT8)
1. **Lazy Model Manager (`model_loader.py`):**
   - `get_whisper(model_size="base")` loads `Systran/faster-whisper-base` (default speed) or `small` (accuracy/Hindi/CS jargon) with `device="cpu"`, `compute_type="int8"`, `cpu_threads=8`, cached under `D:\StudyMateCache\huggingface`, plus `unload_whisper()` for RAM hygiene.
2. **FFmpeg Preprocessing & Segmentation (`transcription_service.py`):**
   - Extract `16 kHz` mono PCM WAV via `imageio-ffmpeg` binary (`TEMP` on `D:\StudyMateCache\temp`, always deleted in `finally`).
   - Configurable duration cap (e.g. `180 min` max) and VAD-filtered (`vad_filter=True`) timestamped segment decoding so long lectures stream segment-by-segment progress % cleanly into `BackgroundJob` and honor cooperative cancellation!
   - Support English (`en`), Hindi (`hi`), and auto-detect (`auto`); disclose mixed Hinglish accuracy limits honestly.
3. **Module I CPU Latency Estimates (`i7-1355U`, 10 cores / 12 threads, INT8):**
   - `tiny` (`~350 MB` RAM): ~8–12x real-time (10-min audio ≈ **50–75s**).
   - `base` (`~450 MB` RAM, recommended default): ~5–8x real-time (10-min audio ≈ **75–120s**).
   - `small` (`~750 MB` RAM, optional accuracy/Hindi mode): ~2–3.5x real-time (10-min audio ≈ **180–300s**).
4. **Module I Model Evaluation & Optional Training Plan:**
   - **Evaluation (`ml_pipeline/eval_module_i_whisper.py`):** Evaluate `tiny`, `base`, and `small` INT8 on licensed public subsets (`LibriSpeech test-clean` CC BY 4.0, `Google FLEURS en_in` & `hi_in` Apache-2.0) measuring WER, CER, CS technical-term recall, timestamp overlap, CPU RTF, and RAM.
   - **Optional Fine-Tuning (`03_StudyMate_Module_I_Whisper_Optional.ipynb`):** LoRA PEFT recipe for Colab T4 GPU (`NPTEL`/`Spoken-SQuAD` public academic lectures), gated **only** if measured evaluation reveals clear terminology/accent gaps and user approves training!

### Batch 5 — Optional Visual Lecture Slide Frame Extraction
1. **Opt-In Mode (`extract_video_slides: bool = False`):**
   - Sample local uploaded video every `3s`, compute grayscale histogram / SSIM delta (`diff > 0.18`), deduplicate static frames & skip near-blank frames, run Tesseract OCR (`ocr_router`), filter noise via `_is_meaningful_ocr_text`, and insert timestamped `[Slide Visual @ mm:ss]` chunks linked cleanly alongside spoken transcript chunks (visually distinct in citations!).
   - Estimated overhead: **~1.5–2.5s per distinct slide transition** on CPU.

### Batch 6 & Batch 7 — Full Pipeline Integration, Clickable Citations & 4-Tab Material Library
- **Citation Upgrades:** Extend `CitationRef` schema with optional `source_url`, `start_sec`, `end_sec`, `timestamp_label`, `doc_id`, `page_number`. In **AI Study Assistant**, **Quizzes**, **Smart Revision**, and **Syllabus Evidence**, YouTube citations render clickable timestamp links (`https://www.youtube.com/watch?v={id}&t={int(start_sec)}s`), handwritten notes link to original page image preview + text excerpt, and local audio/video show timestamps + optional browser `<audio>`/`<video>` `#t=` preview.
- **Material Library UI:** 4 dedicated tabs (`1. Upload Documents`, `2. Handwritten Notes` with multi-page camera/PDF & live editable OCR, `3. YouTube Lecture` with metadata preview + transcript fallback, `4. Audio/Video Lecture` with Whisper size/language & optional slide-OCR toggle) + **Cancel / Retry** background job controls.
- **Model Performance:** Add **Module I** card *only* after actual measured WER/CER/RTF evaluation runs on real public subsets.

### Batch 8 — Comprehensive Real-Material Evaluation & Regression
- Test real clear/dark/rotated handwritten notebook photographs + multi-page handwritten PDF + mixed printed/handwritten PDF, live compliant YouTube caption lecture + captionless/invalid URL + duplicate YouTube import, real short `.mp3` and `.mp4` with optional slide frames, OCR edit-and-reindex verification, clickable citations, RAG/Quiz/Smart Revision/Syllabus updates without inflating mastery, `test_phase10b_regression.py`, full Playwright browser E2E, `docs/phase10b_evaluation_report.md`, and `docs/PROGRESS.md`.

---

## 5. Decisions & Items Awaiting Your Approval Before Proceeding

1. **Approve Phase 10B Architecture & Batches 2–8 Plan:** Including schema extensions (`Document` & `DocumentChunk` + unified catching-up Alembic revision) and the 4-tab Material Library UI.
2. **Approve Installing Local Open-Source Dependencies on `E:\` / `D:\` (~1.0–1.1 GB total across `E:` + `D:`, zero `C:` usage):**
   - `faster-whisper`, `youtube-transcript-api`, `imageio-ffmpeg` into `E:\edi studymate\.venv`
   - Downloading `Systran/faster-whisper-base` (`~75 MB`) and `Systran/faster-whisper-small` (`~245 MB`) INT8 caches to `D:\StudyMateCache\huggingface` when testing Batch 4.
3. **Approve Using Pretrained Whisper INT8 First (`base` default, `small` accuracy/Hindi mode)** and evaluating baseline WER/CER on public `FLEURS`/`LibriSpeech` before deciding whether optional Colab LoRA fine-tuning is warranted.
4. **Confirm Phase 10A Selector/Report Quick Cleanup:** Confirm whether to fix `playwright_e2e_verify.py` placeholders + finalize `docs/phase10a_correction_report.md` immediately before Batch 2 or bundle them cleanly during Phase 10B Batch 8.
