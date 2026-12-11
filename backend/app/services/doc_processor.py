"""Document extractor supporting native PDFs, mixed/scanned PDFs, PPTX, DOCX, TXT, and images."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import inspect
import io
import json
from pathlib import Path
import re
import time

import numpy as np
import pymupdf
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table as DocxTable
from docx.text.paragraph import Paragraph as DocxParagraph
from PIL import Image
from pptx import Presentation

from app.core.config import get_settings
from app.services.ocr_router import extract_text_hybrid_ocr
from app.services.text_chunker import ExtractedUnit


def _emit_prog(progress_cb, pct: float, step: str, telemetry: dict | None = None) -> None:
    if not progress_cb:
        return
    try:
        sig = inspect.signature(progress_cb)
        if len(sig.parameters) >= 3:
            progress_cb(pct, step, telemetry or {})
        else:
            progress_cb(pct, step)
    except Exception:
        progress_cb(pct, step)


def _render_pdf_page_rgb(page, dpi: int) -> Image.Image:
    """Render PyMuPDF page directly into RGB PIL Image without PNG encode/decode overhead."""
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB)
    return Image.frombytes("RGB", (pix.w, pix.h), pix.samples)


def _ocr_cache_dir_for_file(path: Path, ocr_mode: str) -> Path:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    cache_dir = get_settings().ml_cache_root / "ocr_cache" / f"{h.hexdigest()[:24]}_{ocr_mode}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


@dataclass
class DocumentExtractionResult:
    units: list[ExtractedUnit] = field(default_factory=list)
    ocr_used: bool = False
    ocr_avg_confidence: float | None = None
    low_confidence_warning: bool = False
    warnings: list[str] = field(default_factory=list)
    page_or_slide_count: int = 0
    ocr_line_details: list[dict] = field(default_factory=list)


def bundle_images_to_pdf(image_paths: list[Path], out_pdf_path: Path) -> Path:
    """Losslessly package multiple uploaded handwritten note images into one multi-page PDF."""
    if not image_paths:
        raise ValueError("At least one image is required.")
    pdf_doc = pymupdf.open()
    try:
        for img_p in image_paths:
            with Image.open(img_p) as pil_im:
                from PIL import ImageOps

                rgb = ImageOps.exif_transpose(pil_im).convert("RGB")
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                img_bytes = buf.getvalue()
                w, h = rgb.size
            page = pdf_doc.new_page(width=float(w), height=float(h))
            page.insert_image(pymupdf.Rect(0, 0, float(w), float(h)), stream=img_bytes)
        out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_doc.save(str(out_pdf_path))
    finally:
        pdf_doc.close()
    return out_pdf_path


def _ocr_pil_image(
    image: Image.Image,
    ref_label: str,
    page_number: int | None = None,
    slide_number: int | None = None,
    prefer_handwritten: bool = False,
    ocr_mode: str = "fast",
    allow_trocr_fallback: bool = True,
    line_details_sink: list[dict] | None = None,
    line_progress_cb=None,
    cancel_check=None,
) -> ExtractedUnit | None:
    res = extract_text_hybrid_ocr(
        image,
        prefer_handwritten=prefer_handwritten,
        ocr_mode=ocr_mode,
        allow_trocr_fallback=allow_trocr_fallback,
        line_progress_cb=line_progress_cb,
        cancel_check=cancel_check,
    )
    if line_details_sink is not None and res.line_details:
        line_details_sink.append(
            {
                "ref_label": ref_label,
                "page_number": page_number or 1,
                "engine": res.engine,
                "avg_confidence": res.avg_confidence,
                "lines": res.line_details[:120],
            }
        )
    if not res.text.strip():
        return None
    modality = "handwritten_ocr" if (prefer_handwritten or res.engine == "trocr") else "printed_ocr"
    return ExtractedUnit(
        text=res.text,
        ref_label=ref_label,
        page_number=page_number,
        slide_number=slide_number,
        ocr_used=True,
        ocr_engine=res.engine,
        ocr_confidence=res.avg_confidence,
        source_modality=modality,
    )


def extract_pdf_units(
    path: Path,
    prefer_handwritten: bool = False,
    ocr_mode: str = "fast",
    page_start: int | None = None,
    page_end: int | None = None,
    progress_cb=None,
    cancel_check=None,
) -> DocumentExtractionResult:
    """Extract PDF pages with direct RGB rendering, D:-drive page caching, ETA telemetry, and fast/accurate OCR."""
    from app.services.ocr_router import ExtractionCancelledError

    mode = "accurate" if str(ocr_mode).lower() == "accurate" else "fast"
    dpi = 130 if mode == "accurate" else 105
    result = DocumentExtractionResult()
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        raise ValueError(f"Unable to parse PDF '{path.name}': {exc}") from exc

    doc_total = len(doc)
    p_start_idx = max(0, (int(page_start) - 1)) if page_start else 0
    p_end_idx = min(doc_total, int(page_end)) if page_end else doc_total
    if p_end_idx <= p_start_idx:
        p_start_idx, p_end_idx = 0, doc_total
    selected_indices = list(range(p_start_idx, p_end_idx))
    total_selected = max(1, len(selected_indices))
    result.page_or_slide_count = doc_total
    ocr_confs: list[float] = []
    cache_dir = _ocr_cache_dir_for_file(path, mode)
    started_ts = time.perf_counter()
    computed_pages = 0
    computed_sec = 0.0

    try:
        for seq_i, p_idx in enumerate(selected_indices):
            if cancel_check and cancel_check():
                raise ExtractionCancelledError("PDF extraction cancelled by user.")
            page = doc[p_idx]
            pno = p_idx + 1
            ref_label = f"p. {pno}"
            elapsed_total = round(time.perf_counter() - started_ts, 2)
            avg_per_page = (computed_sec / computed_pages) if computed_pages > 0 else None
            rem_pages = total_selected - seq_i
            eta_sec = round(avg_per_page * rem_pages, 1) if avg_per_page is not None else None
            pct = 12.0 + (seq_i / total_selected) * 58.0
            _emit_prog(
                progress_cb,
                round(pct, 1),
                f"extracting_page_{pno}_of_{p_end_idx}",
                {
                    "pages_done": seq_i,
                    "total_pages": total_selected,
                    "pdf_total_pages": doc_total,
                    "current_page": pno,
                    "elapsed_sec": elapsed_total,
                    "sec_per_page": round(avg_per_page, 2) if avg_per_page is not None else None,
                    "eta_sec": eta_sec,
                    "ocr_mode": mode,
                },
            )

            # Reuse D: page cache instantly if already extracted under same file hash & ocr_mode
            cache_file = cache_dir / f"page_{pno}.json"
            if cache_file.exists():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    if cached.get("text"):
                        u = ExtractedUnit(
                            text=cached["text"],
                            ref_label=ref_label,
                            page_number=pno,
                            ocr_used=bool(cached.get("ocr_used")),
                            ocr_engine=cached.get("ocr_engine"),
                            ocr_confidence=cached.get("ocr_confidence"),
                            source_modality=cached.get("source_modality", "text"),
                        )
                        result.units.append(u)
                        if u.ocr_used:
                            result.ocr_used = True
                            if u.ocr_confidence is not None:
                                ocr_confs.append(float(u.ocr_confidence))
                                if float(u.ocr_confidence) < 60.0:
                                    result.low_confidence_warning = True
                        if cached.get("line_detail"):
                            result.ocr_line_details.append(cached["line_detail"])
                    _emit_prog(
                        progress_cb,
                        round(12.0 + ((seq_i + 1) / total_selected) * 58.0, 1),
                        f"cached_page_{pno}_of_{p_end_idx}",
                        {
                            "pages_done": seq_i + 1,
                            "total_pages": total_selected,
                            "pdf_total_pages": doc_total,
                            "current_page": pno,
                            "elapsed_sec": round(time.perf_counter() - started_ts, 2),
                            "ocr_mode": mode,
                            "cached_hit": True,
                        },
                    )
                    continue
                except Exception:
                    pass

            p_t0 = time.perf_counter()
            native_txt = page.get_text("text").strip()
            native_word_cnt = len(re.findall(r"[A-Za-z0-9]{2,}", native_txt))
            images = page.get_images(full=True)
            is_reliable_native = len(native_txt) >= 120 and native_word_cnt >= 20

            page_unit: ExtractedUnit | None = None
            before_details = len(result.ocr_line_details)

            # Scanned / sparse / watermark-only page detection -> run adaptive OCR
            if not is_reliable_native and (len(images) > 0 or len(native_txt) < 120):
                def _line_cb(done_l: int, tot_l: int, _p=pno, _si=seq_i) -> None:
                    if progress_cb:
                        base_pct = 12.0 + (_si / total_selected) * 58.0
                        span_pct = 58.0 / total_selected
                        _emit_prog(
                            progress_cb,
                            round(base_pct + span_pct * (done_l / max(1, tot_l)), 1),
                            f"ocr_page_{_p}_of_{p_end_idx}_line_{done_l}_of_{tot_l}",
                            {
                                "pages_done": _si,
                                "total_pages": total_selected,
                                "pdf_total_pages": doc_total,
                                "current_page": _p,
                                "elapsed_sec": round(time.perf_counter() - started_ts, 2),
                                "ocr_mode": mode,
                            },
                        )

                pil_img = _render_pdf_page_rgb(page, dpi=dpi)
                ocr_unit = _ocr_pil_image(
                    pil_img,
                    ref_label=ref_label,
                    page_number=pno,
                    prefer_handwritten=prefer_handwritten,
                    ocr_mode=mode,
                    line_details_sink=result.ocr_line_details,
                    line_progress_cb=_line_cb,
                    cancel_check=cancel_check,
                )
                if ocr_unit is not None:
                    ocr_unit.text = f"{native_txt}\n{ocr_unit.text}".strip() if native_txt else ocr_unit.text
                    page_unit = ocr_unit
                    result.units.append(ocr_unit)
                    result.ocr_used = True
                    if ocr_unit.ocr_confidence is not None:
                        ocr_confs.append(ocr_unit.ocr_confidence)
                        if ocr_unit.ocr_confidence < 60.0:
                            result.low_confidence_warning = True
                elif native_txt:
                    page_unit = ExtractedUnit(text=native_txt, ref_label=ref_label, page_number=pno)
                    result.units.append(page_unit)
                else:
                    result.warnings.append(f"Page {pno}: no extractable text or OCR output.")
            else:
                extra_ocr_parts: list[str] = []
                if len(images) > 0 and len(native_txt) < 250:
                    pil_img = _render_pdf_page_rgb(page, dpi=dpi)
                    ocr_unit = _ocr_pil_image(
                        pil_img,
                        ref_label=ref_label,
                        page_number=pno,
                        prefer_handwritten=prefer_handwritten,
                        ocr_mode=mode,
                        cancel_check=cancel_check,
                    )
                    if ocr_unit and len(ocr_unit.text) > len(native_txt) + 20:
                        extra_ocr_parts.append(ocr_unit.text)
                        result.ocr_used = True
                        if ocr_unit.ocr_confidence is not None:
                            ocr_confs.append(ocr_unit.ocr_confidence)

                full_page_txt = "\n".join([native_txt, *extra_ocr_parts]).strip()
                page_unit = ExtractedUnit(text=full_page_txt, ref_label=ref_label, page_number=pno)
                result.units.append(page_unit)

            computed_pages += 1
            computed_sec += time.perf_counter() - p_t0
            if page_unit is not None:
                try:
                    new_det = (
                        result.ocr_line_details[before_details]
                        if len(result.ocr_line_details) > before_details
                        else None
                    )
                    cache_file.write_text(
                        json.dumps(
                            {
                                "page_number": pno,
                                "text": page_unit.text,
                                "ocr_used": page_unit.ocr_used,
                                "ocr_engine": page_unit.ocr_engine,
                                "ocr_confidence": page_unit.ocr_confidence,
                                "source_modality": page_unit.source_modality,
                                "line_detail": new_det,
                            },
                            ensure_ascii=False,
                        ),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
    finally:
        doc.close()

    if ocr_confs:
        result.ocr_avg_confidence = round(float(np.mean(ocr_confs)), 2)
    return result


_TOC_LINE_RE = re.compile(r"^\d+(?:\.\d+)+\s+\S")
_FLUFF_SLIDE_RE = re.compile(r"^(?:thank\s*you!?|any\s+questions\??|q\s*&\s*a|the\s+end)$", re.IGNORECASE)


def _norm_boilerplate_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip()).lower()


def _is_meaningful_ocr_text(text: str, conf: float | None) -> bool:
    """Filter decorative cover-art OCR garbage from genuine educational diagram/screenshot text."""
    stripped = (text or "").strip()
    if len(stripped) < 12:
        return False
    tokens = [t for t in re.split(r"\s+", stripped) if t]
    alpha_words = [t for t in tokens if re.match(r"^[A-Za-z]{2,}[.,:;!?()\"']*$", t)]
    if conf is not None and conf < 42.0 and len(alpha_words) < 6:
        return False
    if len(alpha_words) < 3 and (conf is None or conf < 55.0):
        return False
    ratio = len(alpha_words) / max(1, len(tokens))
    return ratio >= 0.42 or (len(alpha_words) >= 6 and ratio >= 0.30)


def _format_table_rows(rows: list[list[str]]) -> str:
    """Format table rows compactly, removing merged-cell duplicates."""
    cleaned_rows: list[list[str]] = []
    for raw_cells in rows:
        deduped: list[str] = []
        for cell in raw_cells:
            c = re.sub(r"\s+", " ", cell.strip())
            if not deduped or deduped[-1] != c:
                deduped.append(c)
        if any(deduped):
            cleaned_rows.append(deduped)
    if not cleaned_rows:
        return ""
    header = cleaned_rows[0]
    lines: list[str] = [" | ".join(header)]
    for row in cleaned_rows[1:]:
        if len(row) == len(header) and len(header) >= 2:
            paired = "; ".join(f"{h}: {v}" for h, v in zip(header, row) if h and v)
            lines.append(paired or " | ".join(row))
        else:
            lines.append(" | ".join(v for v in row if v))
    return "\n".join(lines)


def _collect_pptx_slide_elements(shapes, text_blocks: list[dict], table_texts: list[str], images: list[dict]) -> None:
    """Recursively collect text boxes, tables, and unique images from PPTX shapes (including GroupShapes)."""
    for shape in shapes:
        if getattr(shape, "shape_type", None) == 6 and hasattr(shape, "shapes"):  # GroupShape
            _collect_pptx_slide_elements(shape.shapes, text_blocks, table_texts, images)
            continue

        if getattr(shape, "has_table", False):
            rows = [[c.text for c in r.cells] for r in shape.table.rows]
            tbl_str = _format_table_rows(rows)
            if tbl_str:
                table_texts.append(tbl_str)
            continue

        if hasattr(shape, "text") and shape.text and shape.text.strip():
            is_title = False
            try:
                if getattr(shape, "is_placeholder", False) and shape.placeholder_format.type in (1, 3):  # TITLE / CENTER_TITLE
                    is_title = True
            except Exception:
                pass
            text_blocks.append(
                {
                    "text": shape.text.strip(),
                    "top": int(getattr(shape, "top", 0) or 0),
                    "left": int(getattr(shape, "left", 0) or 0),
                    "is_title": is_title,
                }
            )
            continue

        if getattr(shape, "shape_type", None) == 13 and hasattr(shape, "image"):  # PICTURE
            try:
                blob = shape.image.blob
                digest = hashlib.sha256(blob).hexdigest()
                images.append({"blob": blob, "sha256": digest})
            except Exception:
                pass


def extract_pptx_units(path: Path) -> DocumentExtractionResult:
    """Extract clean PPTX slide titles, body text, tables, notes, and meaningful diagram OCR without chrome boilerplate."""
    result = DocumentExtractionResult()
    try:
        prs = Presentation(path)
    except Exception as exc:
        raise ValueError(f"Unable to parse PPTX '{path.name}': {exc}") from exc

    n_slides = len(prs.slides)
    result.page_or_slide_count = n_slides
    ocr_confs: list[float] = []

    # Pass 1: Collect raw elements per slide and frequency of lines/shapes/images to detect repeating templates
    slide_raw: list[dict] = []
    line_slide_freq: Counter[str] = Counter()
    shape_slide_freq: Counter[str] = Counter()
    img_slide_freq: Counter[str] = Counter()

    for s_idx, slide in enumerate(prs.slides, start=1):
        blocks: list[dict] = []
        tables: list[str] = []
        images: list[dict] = []
        _collect_pptx_slide_elements(slide.shapes, blocks, tables, images)

        notes = ""
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()

        title_hint = ""
        try:
            if slide.shapes.title and slide.shapes.title.text:
                title_hint = re.sub(r"\s+", " ", slide.shapes.title.text.strip())
        except Exception:
            pass

        seen_lines_this_slide: set[str] = set()
        seen_shapes_this_slide: set[str] = set()
        for blk in blocks:
            snorm = _norm_boilerplate_line(blk["text"])
            if snorm and snorm not in seen_shapes_this_slide:
                shape_slide_freq[snorm] += 1
                seen_shapes_this_slide.add(snorm)
            for raw_ln in blk["text"].splitlines():
                lnorm = _norm_boilerplate_line(raw_ln)
                if lnorm and lnorm not in seen_lines_this_slide:
                    line_slide_freq[lnorm] += 1
                    seen_lines_this_slide.add(lnorm)

        seen_imgs: set[str] = set()
        for im in images:
            if im["sha256"] not in seen_imgs:
                img_slide_freq[im["sha256"]] += 1
                seen_imgs.add(im["sha256"])

        slide_raw.append(
            {
                "s_idx": s_idx,
                "title_hint": title_hint,
                "blocks": blocks,
                "tables": tables,
                "images": images,
                "notes": notes,
            }
        )

    repeat_threshold = max(3, int(n_slides * 0.25)) if n_slides >= 4 else 999
    agenda_emitted = False

    # Pass 2: Build clean educational units per slide
    for item in slide_raw:
        s_idx = item["s_idx"]
        ref_label = f"Slide {s_idx}"
        blocks = sorted(item["blocks"], key=lambda b: (0 if b["is_title"] else 1, b["top"], b["left"]))

        kept_blocks: list[str] = []
        dropped_toc_blocks: list[str] = []

        for blk in blocks:
            raw_txt = blk["text"]
            bnorm = _norm_boilerplate_line(raw_txt)
            # Drop tiny repeating page numbers ("1") or exact repeating template headers/footers across slides
            if len(raw_txt.strip()) <= 4 and raw_txt.strip().isdigit() and shape_slide_freq[bnorm] >= repeat_threshold:
                continue

            lines = [re.sub(r"[ \t]+", " ", ln.strip()) for ln in raw_txt.splitlines() if ln.strip()]
            if not lines:
                continue

            # Check if this text box is mostly a repeating sidebar/TOC menu
            toc_or_repeat_count = sum(
                1 for ln in lines if line_slide_freq[_norm_boilerplate_line(ln)] >= repeat_threshold
            )
            if len(lines) >= 4 and toc_or_repeat_count / len(lines) >= 0.65:
                # Preserve non-repeating non-TOC lines inside mixed boxes if any
                non_rep = [
                    ln
                    for ln in lines
                    if line_slide_freq[_norm_boilerplate_line(ln)] < repeat_threshold and not _TOC_LINE_RE.match(ln)
                ]
                if non_rep:
                    kept_blocks.append("\n".join(non_rep))
                else:
                    dropped_toc_blocks.append("\n".join(lines))
                continue

            if shape_slide_freq[bnorm] >= repeat_threshold and len(raw_txt) < 120:
                # Could be repeating section super-header like "PassivE Reconnaisance mETHODS"; keep once as title hint!
                if not item["title_hint"]:
                    item["title_hint"] = raw_txt.strip()
                continue

            kept_blocks.append("\n".join(lines))

        parts: list[str] = list(kept_blocks)
        for tbl in item["tables"]:
            parts.append(f"[Table]\n{tbl}")
        if item["notes"]:
            parts.append(f"[Speaker Notes] {item['notes']}")

        # OCR non-repeating educational images (diagrams/screenshots) and cover images only if meaningful
        body_chars_before_ocr = sum(len(p) for p in parts)
        if item["images"]:
            candidate_imgs = [im for im in item["images"] if img_slide_freq[im["sha256"]] < repeat_threshold]
            for im in candidate_imgs[:2]:
                try:
                    pil_img = Image.open(io.BytesIO(im["blob"]))
                except Exception:
                    continue
                w, h = pil_img.size
                if w < 150 or h < 90:
                    continue
                # Slide diagrams/screenshots are printed graphics; use fast Tesseract unless slide has no text at all
                use_trocr = body_chars_before_ocr < 20 and s_idx > 1
                ocr_u = _ocr_pil_image(
                    pil_img,
                    ref_label=ref_label,
                    slide_number=s_idx,
                    allow_trocr_fallback=use_trocr,
                )
                if ocr_u and _is_meaningful_ocr_text(ocr_u.text, ocr_u.ocr_confidence):
                    if s_idx == 1 and (ocr_u.ocr_confidence or 0) < 55.0:
                        continue
                    parts.append(f"[Diagram Text]\n{ocr_u.text}" if body_chars_before_ocr >= 20 else ocr_u.text)
                    result.ocr_used = True
                    if ocr_u.ocr_confidence is not None:
                        ocr_confs.append(ocr_u.ocr_confidence)

        # Keep outline/agenda slide once if the whole slide is primarily an outline (like Slide 2)
        if not parts and dropped_toc_blocks and not agenda_emitted:
            parts.append("[Chapter Outline]\n" + "\n".join(dropped_toc_blocks[:1]))
            agenda_emitted = True

        joined = "\n\n".join(p.strip() for p in parts if p.strip()).strip()
        if not joined or _FLUFF_SLIDE_RE.match(joined):
            continue

        # Derive clean slide section_title for metadata and downstream retrieval
        sec_title = item["title_hint"].strip() if item["title_hint"] else ""
        if not sec_title:
            first_line = joined.splitlines()[0].strip(" :.-")
            if 3 <= len(first_line) <= 95 and not first_line.startswith("["):
                sec_title = first_line

        result.units.append(
            ExtractedUnit(
                text=joined,
                ref_label=ref_label,
                slide_number=s_idx,
                section_title=sec_title[:120] if sec_title else None,
            )
        )

    if ocr_confs:
        result.ocr_avg_confidence = round(float(np.mean(ocr_confs)), 2)
        if result.ocr_avg_confidence < 60.0:
            result.low_confidence_warning = True
    return result


def extract_docx_units(path: Path) -> DocumentExtractionResult:
    """Extract DOCX headings, paragraphs, and tables in document order under cohesive section units."""
    result = DocumentExtractionResult()
    try:
        doc = DocxDocument(path)
    except Exception as exc:
        raise ValueError(f"Unable to parse DOCX '{path.name}': {exc}") from exc

    cur_major_sec = "Introduction"
    cur_sub_sec: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            sec = cur_major_sec[:120]
            result.units.append(ExtractedUnit(text=joined, ref_label=f"Sec. {sec}", section_title=sec))
        buf = []

    # Iterate actual XML body children in order so tables remain attached to their section!
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = DocxParagraph(child, doc)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = para.style.name if para.style else ""
            if style_name in {"Title", "Heading 1", "Heading 2"}:
                _flush()
                cur_major_sec = txt[:100]
                cur_sub_sec = None
            elif style_name.startswith("Heading"):
                cur_words = sum(len(x.split()) for x in buf)
                if cur_words >= 180:
                    _flush()
                cur_sub_sec = txt[:100]
                buf.append(f"\n{cur_sub_sec}:")
            else:
                buf.append(txt)
        elif isinstance(child, CT_Tbl):
            tbl = DocxTable(child, doc)
            rows = [[c.text for c in r.cells] for r in tbl.rows]
            tbl_str = _format_table_rows(rows)
            if tbl_str:
                if cur_sub_sec:
                    buf.append(f"[Table - {cur_sub_sec}]\n{tbl_str}")
                else:
                    buf.append(f"[Table]\n{tbl_str}")

    _flush()
    result.page_or_slide_count = max(1, len(result.units))
    return result


def extract_txt_units(path: Path) -> DocumentExtractionResult:
    """Extract UTF-8/latin1 text or Markdown sections."""
    result = DocumentExtractionResult()
    raw = path.read_text(encoding="utf-8", errors="replace")
    cur_sec = "Document Body"
    buf: list[str] = []

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("#"):
            if buf:
                result.units.append(
                    ExtractedUnit(text="\n".join(buf), ref_label=f"Sec. {cur_sec}", section_title=cur_sec)
                )
                buf = []
            cur_sec = s.lstrip("#").strip()[:80] or "Section"
        elif s:
            buf.append(s)

    if buf:
        result.units.append(ExtractedUnit(text="\n".join(buf), ref_label=f"Sec. {cur_sec}", section_title=cur_sec))

    result.page_or_slide_count = max(1, len(result.units))
    return result


def extract_image_units(
    path: Path,
    prefer_handwritten: bool = True,
    ocr_mode: str = "fast",
    progress_cb=None,
    cancel_check=None,
) -> DocumentExtractionResult:
    """Extract text from scanned document or handwritten note image (single or multi-frame) via hybrid OCR."""
    result = DocumentExtractionResult(page_or_slide_count=1, ocr_used=True)
    try:
        pil_img = Image.open(path)
    except Exception as exc:
        raise ValueError(f"Unable to open image '{path.name}': {exc}") from exc

    n_frames = max(1, int(getattr(pil_img, "n_frames", 1) or 1))
    result.page_or_slide_count = n_frames
    confs: list[float] = []
    for f_idx in range(n_frames):
        if n_frames > 1:
            pil_img.seek(f_idx)
        pno = f_idx + 1
        ref_label = f"Image p. {pno}"

        def _line_cb(done_l: int, tot_l: int, _p=pno) -> None:
            if progress_cb:
                base_pct = 15.0 + ((_p - 1) / max(1, n_frames)) * 55.0
                span_pct = 55.0 / max(1, n_frames)
                _emit_prog(
                    progress_cb,
                    round(base_pct + span_pct * (done_l / max(1, tot_l)), 1),
                    f"ocr_image_p{_p}_line_{done_l}_of_{tot_l}",
                    {"pages_done": _p - 1, "total_pages": n_frames, "current_page": _p, "ocr_mode": ocr_mode},
                )

        ocr_res = extract_text_hybrid_ocr(
            pil_img.copy(),
            prefer_handwritten=prefer_handwritten,
            ocr_mode=ocr_mode,
            line_progress_cb=_line_cb,
            cancel_check=cancel_check,
        )
        if ocr_res.error_message:
            result.warnings.append(ocr_res.error_message)
        if ocr_res.low_confidence_warning:
            result.low_confidence_warning = True
        if ocr_res.line_details:
            result.ocr_line_details.append(
                {
                    "ref_label": ref_label,
                    "page_number": pno,
                    "engine": ocr_res.engine,
                    "avg_confidence": ocr_res.avg_confidence,
                    "lines": ocr_res.line_details[:120],
                }
            )
        if ocr_res.text.strip():
            confs.append(ocr_res.avg_confidence)
            modality = "handwritten_ocr" if (prefer_handwritten or ocr_res.engine == "trocr") else "printed_ocr"
            result.units.append(
                ExtractedUnit(
                    text=ocr_res.text,
                    ref_label=ref_label,
                    page_number=pno,
                    ocr_used=True,
                    ocr_engine=ocr_res.engine,
                    ocr_confidence=ocr_res.avg_confidence,
                    source_modality=modality,
                )
            )
    if confs:
        result.ocr_avg_confidence = round(sum(confs) / len(confs), 2)
    else:
        result.ocr_avg_confidence = 0.0
        result.low_confidence_warning = True
        result.warnings.append("No legible text detected by OCR.")
    return result


def extract_document(
    path: Path,
    doc_format: str,
    prefer_handwritten: bool = False,
    ocr_mode: str = "fast",
    page_start: int | None = None,
    page_end: int | None = None,
    progress_cb=None,
    cancel_check=None,
) -> DocumentExtractionResult:
    """Dispatch document extraction based on validated doc_format."""
    if doc_format == "pdf":
        return extract_pdf_units(
            path,
            prefer_handwritten=prefer_handwritten,
            ocr_mode=ocr_mode,
            page_start=page_start,
            page_end=page_end,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
    if doc_format == "pptx":
        return extract_pptx_units(path)
    if doc_format == "docx":
        return extract_docx_units(path)
    if doc_format == "txt":
        return extract_txt_units(path)
    if doc_format == "image":
        return extract_image_units(
            path,
            prefer_handwritten=prefer_handwritten,
            ocr_mode=ocr_mode,
            progress_cb=progress_cb,
            cancel_check=cancel_check,
        )
    raise ValueError(f"Unsupported doc_format: {doc_format}")
