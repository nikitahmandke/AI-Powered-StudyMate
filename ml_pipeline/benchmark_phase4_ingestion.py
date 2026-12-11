"""Phase 4 benchmark script measuring extraction quality, OCR accuracy, speed, and RSS RAM."""

from __future__ import annotations

import io
import json
import tempfile
import time
from pathlib import Path

import psutil
import pymupdf
from docx import Document as DocxDocument
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation

from app.db.models import User
from app.db.session import SessionLocal, init_db
from app.services.ingestion_pipeline import ingest_local_document
from app.services.model_loader import get_model_manager
from ml_pipeline.utils import EVAL_ROOT, compute_cer_wer


def _rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024 ** 2), 2)


def main() -> None:
    init_db()
    db = SessionLocal()
    uid = "phase4_bench_user"
    if not db.get(User, uid):
        db.add(User(id=uid, email="bench4@studymate.local", password_hash="x", full_name="Bench4"))
        db.commit()

    metrics: dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)

        # 1. Mixed 3-page PDF (2 native pages + 1 scanned page)
        pdf_p = tdir / "CS_Algorithms_Mixed.pdf"
        doc = pymupdf.open()
        for pno in (1, 2):
            page = doc.new_page()
            page.insert_text(
                (50, 72),
                f"Design and Analysis of Algorithms Page {pno}\n"
                "Dynamic programming solves optimization problems by combining overlapping subproblems and optimal substructure. "
                "Dijkstra algorithm finds shortest paths in weighted graphs with non-negative edges using a priority queue.",
            )
        p3 = doc.new_page()
        img = Image.new("RGB", (900, 220), "white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=24) if hasattr(ImageFont, "load_default") else ImageFont.load_default()
        draw.text((30, 40), "Scanned Page 3: Kruskal MST uses Union Find", fill="black", font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        p3.insert_image(pymupdf.Rect(40, 40, 540, 200), stream=buf.getvalue())
        doc.save(pdf_p)
        doc.close()

        t0 = time.perf_counter()
        r_pdf = ingest_local_document(db, uid, pdf_p)
        metrics["mixed_pdf_3pages"] = {
            "status": r_pdf.status,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "chunks": r_pdf.chunk_count,
            "ocr_used": r_pdf.ocr_used,
            "ocr_conf": r_pdf.ocr_avg_confidence,
            "pred_subject": r_pdf.classification.predicted_subject if r_pdf.classification else None,
            "cls_conf": r_pdf.classification.confidence if r_pdf.classification else None,
            "rss_mb": _rss_mb(),
        }

        # 2. PPTX & DOCX speed
        pptx_p = tdir / "CN_Routing.pptx"
        prs = Presentation()
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = "OSPF Link State Routing"
        s.placeholders[1].text = "Routers flood link state advertisements across the autonomous system to build shortest path trees."
        prs.save(pptx_p)
        t0 = time.perf_counter()
        r_pptx = ingest_local_document(db, uid, pptx_p)
        metrics["pptx_1slide"] = {
            "status": r_pptx.status,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "chunks": r_pptx.chunk_count,
            "pred_subject": r_pptx.classification.predicted_subject if r_pptx.classification else None,
        }

        docx_p = tdir / "DBMS_Transactions.docx"
        dx = DocxDocument()
        dx.add_heading("ACID Properties", level=1)
        dx.add_paragraph("Atomicity, Consistency, Isolation, and Durability guarantee reliable database transactions under concurrency and crash recovery.")
        dx.save(docx_p)
        t0 = time.perf_counter()
        r_docx = ingest_local_document(db, uid, docx_p)
        metrics["docx_1sec"] = {
            "status": r_docx.status,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "chunks": r_docx.chunk_count,
            "pred_subject": r_docx.classification.predicted_subject if r_docx.classification else None,
        }

        # 3. 10 real handwritten IAM test lines
        iam_rows = [json.loads(l) for l in Path("D:/StudyMateData/processed/module_a_iam/test.jsonl").read_text(encoding="utf-8").splitlines()[:10]]
        preds, refs = [], []
        t0 = time.perf_counter()
        for row in iam_rows:
            r_hw = ingest_local_document(db, uid, Path(row["image_path"]), original_filename="note.png", prefer_handwritten=True)
            from app.db.models import DocumentChunk
            ch = db.query(DocumentChunk).filter_by(document_id=r_hw.document_id).first()
            preds.append(ch.text_content if ch else "")
            refs.append(row["text"])
        hw_elapsed = time.perf_counter() - t0
        cer_wer = compute_cer_wer(preds, refs)
        metrics["handwritten_iam_10lines"] = {
            "elapsed_sec": round(hw_elapsed, 3),
            "sec_per_line": round(hw_elapsed / len(iam_rows), 3),
            **cer_wer,
            "rss_mb": _rss_mb(),
        }

    get_model_manager().unload_trocr()
    db.close()
    out_file = EVAL_ROOT / "phase4_ingestion_benchmark.json"
    out_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
