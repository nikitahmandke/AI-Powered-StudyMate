"""Phase 2: Automated extraction, chunking, and candidate-labeling helper for custom CS materials.

Processes any user-supplied files dropped into D:\\StudyMateData\\custom\\raw_inputs\\
and produces pre-labeled candidate JSONL files under annotation_candidates/ for quick verification.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
import pytesseract
from docx import Document as DocxDocument
from pptx import Presentation
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CUSTOM_ROOT = Path("D:/StudyMateData/custom")
RAW_INPUTS = CUSTOM_ROOT / "raw_inputs"
CANDIDATES_DIR = CUSTOM_ROOT / "annotation_candidates"
TESSERACT_EXE = Path("D:/Tools/Tesseract-OCR/tesseract.exe")


def extract_chunks_from_file(path: Path, subject: str, chunk_words: int = 220, overlap: int = 40) -> list[dict[str, Any]]:
    """Extract text with format-aware reference labels (Page, Slide, Section)."""
    ext = path.suffix.lower()
    raw_units: list[tuple[str, str]] = []  # (ref_label, text)

    if ext == ".pdf":
        doc = pymupdf.open(path)
        for pno in range(len(doc)):
            txt = doc[pno].get_text("text").strip()
            if txt:
                raw_units.append((f"p. {pno + 1}", txt))
    elif ext == ".pptx":
        prs = Presentation(path)
        for sno, slide in enumerate(prs.slides, start=1):
            texts = [sh.text.strip() for sh in slide.shapes if hasattr(sh, "text") and sh.text.strip()]
            if texts:
                raw_units.append((f"Slide {sno}", "\n".join(texts)))
    elif ext == ".docx":
        d = DocxDocument(path)
        cur_sec = "Sec. Intro"
        buf: list[str] = []
        for p in d.paragraphs:
            t = p.text.strip()
            if not t:
                continue
            if p.style and p.style.name.startswith("Heading"):
                if buf:
                    raw_units.append((cur_sec, "\n".join(buf)))
                    buf = []
                cur_sec = f"Sec. {t[:60]}"
            else:
                buf.append(t)
        if buf:
            raw_units.append((cur_sec, "\n".join(buf)))
    elif ext in {".txt", ".md"}:
        txt = path.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            raw_units.append(("Sec. Full", txt))

    chunks: list[dict[str, Any]] = []
    c_idx = 0
    for ref_label, body in raw_units:
        words = body.split()
        step = max(1, chunk_words - overlap)
        for start in range(0, len(words), step):
            seg = " ".join(words[start : start + chunk_words]).strip()
            if len(seg) < 40:
                continue
            chunks.append({
                "doc_id": path.stem,
                "source_filename": path.name,
                "subject_label": subject,
                "ref_label": ref_label,
                "chunk_id": f"{path.stem}_c{c_idx:04d}",
                "text": seg,
                "verified": False,
            })
            c_idx += 1
            if start + chunk_words >= len(words):
                break
    return chunks


def _read_raw_lines(path: Path) -> list[str]:
    """Read line-preserved text from TXT, MD, PDF, DOCX, or PPTX."""
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()
    if ext == ".pdf":
        doc = pymupdf.open(path)
        return "\n".join(doc[p].get_text("text") for p in range(len(doc))).splitlines()
    if ext == ".docx":
        return [p.text for p in DocxDocument(path).paragraphs]
    if ext == ".pptx":
        lines: list[str] = []
        for slide in Presentation(path).slides:
            for sh in slide.shapes:
                if hasattr(sh, "text"):
                    lines.extend(sh.text.splitlines())
        return lines
    return []


def parse_syllabus_lines(path: Path) -> list[dict[str, Any]]:
    """Heuristically extract Unit & Topic candidates from an uploaded syllabus file."""
    topics: list[dict[str, Any]] = []
    cur_unit = 1
    cur_unit_title = "Unit 1"
    for line in _read_raw_lines(path):
        s = line.strip(" -•\t")
        if len(s) < 5:
            continue
        m = re.match(r"^(?:UNIT|MODULE)\s*[-:]?\s*(\d+|[IVX]+)\s*[:.-]?\s*(.*)$", s, flags=re.IGNORECASE)
        if m:
            cur_unit_title = s[:120]
            try:
                cur_unit = int(m.group(1))
            except ValueError:
                cur_unit += 1
            continue
        topics.append({
            "syllabus_id": path.stem,
            "subject": path.stem.split("_")[0].upper(),
            "unit_number": cur_unit,
            "unit_title": cur_unit_title,
            "topic_title": s[:180],
        })
    return topics


def segment_handwritten_lines(hw_root: Path, out_img_dir: Path) -> list[dict[str, Any]]:
    """Auto-crop handwritten page images into line images + candidate Tesseract OCR text."""
    if TESSERACT_EXE.exists():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_EXE)

    out_img_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []

    for writer_dir in sorted(hw_root.iterdir()):
        if not writer_dir.is_dir():
            continue
        writer_id = writer_dir.name
        for img_path in sorted(writer_dir.glob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            blur = cv2.GaussianBlur(img, (3, 3), 0)
            _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            proj = np.sum(thresh > 0, axis=1)
            in_line = False
            y0 = 0
            line_idx = 0
            for y, val in enumerate(proj):
                if val > 10 and not in_line:
                    in_line = True
                    y0 = max(0, y - 4)
                elif (val <= 10 or y == len(proj) - 1) and in_line:
                    in_line = False
                    y1 = min(img.shape[0], y + 4)
                    if y1 - y0 < 18:
                        continue
                    crop = img[y0:y1, :]
                    crop_path = out_img_dir / f"{writer_id}_{img_path.stem}_l{line_idx:03d}.png"
                    cv2.imwrite(str(crop_path), crop)
                    cand_txt = ""
                    if TESSERACT_EXE.exists():
                        cand_txt = pytesseract.image_to_string(crop, config="--psm 7").strip()
                    candidates.append({
                        "sample_id": f"{writer_id}_{img_path.stem}_l{line_idx:03d}",
                        "image_path": str(crop_path),
                        "writer_id": writer_id,
                        "candidate_ocr_text": cand_txt,
                        "verified_text": "",
                        "verified": False,
                    })
                    line_idx += 1
    return candidates


def generate_candidate_labels() -> dict[str, int]:
    """Process any available custom raw_inputs and emit candidate JSONL files."""
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)
    summary = {"material_chunks": 0, "syllabus_topics": 0, "mapping_candidates": 0, "duplicate_candidates": 0, "handwritten_lines": 0}

    all_chunks: list[dict[str, Any]] = []
    mat_root = RAW_INPUTS / "materials"
    if mat_root.exists():
        for subj_dir in sorted(mat_root.iterdir()):
            if not subj_dir.is_dir():
                continue
            for fpath in sorted(subj_dir.glob("*")):
                if fpath.is_file():
                    all_chunks.extend(extract_chunks_from_file(fpath, subject=subj_dir.name))

    if all_chunks:
        with (CANDIDATES_DIR / "material_chunks_candidates.jsonl").open("w", encoding="utf-8") as f:
            for c in all_chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
    summary["material_chunks"] = len(all_chunks)

    all_topics: list[dict[str, Any]] = []
    syl_root = RAW_INPUTS / "syllabi"
    if syl_root.exists():
        for fpath in sorted(syl_root.glob("*")):
            if fpath.is_file():
                all_topics.extend(parse_syllabus_lines(fpath))
    summary["syllabus_topics"] = len(all_topics)

    # Candidate syllabus mapping triplets via TF-IDF cosine
    if all_topics and all_chunks:
        vec = TfidfVectorizer(stop_words="english", max_features=10000)
        chunk_texts = [c["text"] for c in all_chunks]
        topic_texts = [t["topic_title"] for t in all_topics]
        mat = vec.fit_transform(chunk_texts + topic_texts)
        c_mat = mat[: len(chunk_texts)]
        t_mat = mat[len(chunk_texts) :]
        sims = cosine_similarity(t_mat, c_mat)

        map_rows = []
        for ti, topic in enumerate(all_topics):
            top_indices = np.argsort(-sims[ti])[:3]
            for ci in top_indices:
                sc = float(sims[ti, ci])
                cand_lbl = 2 if sc >= 0.30 else (1 if sc >= 0.15 else 0)
                map_rows.append({
                    "syllabus_id": topic["syllabus_id"],
                    "subject": topic["subject"],
                    "unit_number": topic["unit_number"],
                    "topic_title": topic["topic_title"],
                    "chunk_id": all_chunks[ci]["chunk_id"],
                    "chunk_text": all_chunks[ci]["text"],
                    "candidate_tfidf_sim": round(sc, 4),
                    "candidate_label": cand_lbl,
                    "verified_label": None,
                    "verified": False,
                })
        with (CANDIDATES_DIR / "syllabus_mapping_candidates.jsonl").open("w", encoding="utf-8") as f:
            for r in map_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["mapping_candidates"] = len(map_rows)

    # Candidate near-duplicate pairs across different documents
    if len(all_chunks) >= 2:
        vec = TfidfVectorizer(stop_words="english", max_features=10000)
        c_mat = vec.fit_transform([c["text"] for c in all_chunks])
        sims = cosine_similarity(c_mat)
        dup_rows = []
        for i in range(len(all_chunks)):
            for j in range(i + 1, len(all_chunks)):
                if all_chunks[i]["doc_id"] == all_chunks[j]["doc_id"]:
                    continue
                sc = float(sims[i, j])
                if sc >= 0.25:
                    dup_rows.append({
                        "pair_id": f"cand_dup_{i}_{j}",
                        "cluster_id": f"{all_chunks[i]['doc_id']}_{all_chunks[j]['doc_id']}",
                        "text_a": all_chunks[i]["text"],
                        "text_b": all_chunks[j]["text"],
                        "candidate_tfidf_sim": round(sc, 4),
                        "candidate_label": 2 if sc >= 0.65 else 1,
                        "verified_label": None,
                        "verified": False,
                    })
        with (CANDIDATES_DIR / "duplicate_pairs_candidates.jsonl").open("w", encoding="utf-8") as f:
            for r in dup_rows[:500]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["duplicate_candidates"] = min(len(dup_rows), 500)

    hw_root = RAW_INPUTS / "handwritten"
    if hw_root.exists():
        hw_rows = segment_handwritten_lines(hw_root, CANDIDATES_DIR / "hw_lines")
        if hw_rows:
            with (CANDIDATES_DIR / "handwritten_lines_candidates.jsonl").open("w", encoding="utf-8") as f:
                for r in hw_rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["handwritten_lines"] = len(hw_rows)

    return summary


if __name__ == "__main__":
    res = generate_candidate_labels()
    print("Custom candidate generation summary:", json.dumps(res, indent=2))
