"""Hybrid OCR router: OpenCV illumination/deskew/perspective preprocessing, reading-order segmentation, Tesseract 5 & TrOCR."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageOps

from app.core.config import get_settings
from app.services.model_loader import get_model_manager


class ExtractionCancelledError(RuntimeError):
    """Raised when a user cancels an active OCR/document ingestion job."""


@dataclass
class OCRResult:
    text: str
    engine: str  # tesseract | trocr | hybrid | failed
    avg_confidence: float  # 0-100 scale
    low_confidence_warning: bool
    line_count: int
    error_message: Optional[str] = None
    line_details: list[dict[str, Any]] = field(default_factory=list)


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates as [top-left, top-right, bottom-right, bottom-left]."""
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _maybe_perspective_correct(gray: np.ndarray) -> np.ndarray:
    """Detect a clear full-page sheet contour photographed against a dark background and dewarp it."""
    import cv2

    h, w = gray.shape[:2]
    if h < 180 or w < 180:
        return gray
    total_area = float(h * w)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.38 * total_area or area > 0.94 * total_area:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            rect = _order_quad_points(approx.reshape(4, 2).astype("float32"))
            w_top = np.linalg.norm(rect[1] - rect[0])
            w_bot = np.linalg.norm(rect[2] - rect[3])
            h_left = np.linalg.norm(rect[3] - rect[0])
            h_right = np.linalg.norm(rect[2] - rect[1])
            dst_w = max(int(max(w_top, w_bot)), 120)
            dst_h = max(int(max(h_left, h_right)), 120)
            dst = np.array(
                [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
                dtype="float32",
            )
            mat = cv2.getPerspectiveTransform(rect, dst)
            return cv2.warpPerspective(gray, mat, (dst_w, dst_h), flags=cv2.INTER_CUBIC)
    return gray


def _deskew_gray(gray: np.ndarray) -> np.ndarray:
    """Correct small rotational skew (0.8..15 deg) using horizontal line / component angles."""
    import cv2

    h, w = gray.shape[:2]
    if h < 120 or w < 120:
        return gray

    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 45), 3))
    connected = cv2.dilate(inv, horiz_kernel, iterations=1)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    angles: list[float] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw < max(30, w // 25) or ch < 6 or ch > h // 3:
            continue
        rect = cv2.minAreaRect(cnt)
        ang = float(rect[-1])
        rw, rh = rect[1]
        if rw < rh:
            ang += 90.0
        if ang > 45.0:
            ang -= 90.0
        if ang < -45.0:
            ang += 90.0
        if abs(ang) <= 15.0:
            angles.append(ang)

    if not angles:
        return gray
    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.8:
        return gray

    center = (w / 2.0, h / 2.0)
    rot = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    return cv2.warpAffine(gray, rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_for_ocr(image: Image.Image, correct_geometry: bool = True) -> np.ndarray:
    """Convert PIL image to shadow-normalized, geometry-corrected, contrast-enhanced grayscale array."""
    import cv2

    # Respect EXIF phone camera orientation tags before converting pixels
    oriented = ImageOps.exif_transpose(image)
    rgb = np.array(oriented.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest > 1600:
        scale = 1600.0 / float(longest)
        gray = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)
    elif w < 260 and h >= 16:
        scale = min(2.0, 260.0 / float(max(1, w)))
        gray = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_CUBIC)

    if correct_geometry and gray.shape[0] >= 180 and gray.shape[1] >= 180:
        gray = _maybe_perspective_correct(gray)
        gray = _deskew_gray(gray)

    # Fast background illumination division removes shadows/uneven lighting without 2s/page NLM CPU stall
    k = max(31, (min(gray.shape[:2]) // 10) | 1)
    k = min(k, 75)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    illumination_std = float(np.std(bg))
    if illumination_std > 12.0:
        norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
        denoised = cv2.medianBlur(norm, 3)
    else:
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    return enhanced


def _merge_boxes_into_lines(boxes: list[tuple[int, int, int, int]], gray_h: int, gray_w: int) -> list[tuple[int, int, int, int]]:
    """Group detected word/fragment boxes into reading-order lines without column scrambling."""
    if not boxes:
        return []

    # Check if two distinct vertical columns exist (e.g. left page vs right page of open notebook)
    centers_x = [x + w / 2.0 for (x, _, w, _) in boxes]
    narrow_boxes = [b for b in boxes if b[2] < gray_w * 0.44]
    has_two_cols = False
    split_x = gray_w / 2.0
    if len(narrow_boxes) >= max(4, int(0.7 * len(boxes))):
        left_side = [b for b in narrow_boxes if (b[0] + b[2]) < gray_w * 0.52]
        right_side = [b for b in narrow_boxes if b[0] > gray_w * 0.48]
        if len(left_side) >= 3 and len(right_side) >= 3:
            has_two_cols = True

    def _cluster_column(col_boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        col_boxes = sorted(col_boxes, key=lambda b: (b[1], b[0]))
        merged: list[tuple[int, int, int, int]] = []
        for x, y, w, h in col_boxes:
            yc = y + h / 2.0
            placed = False
            for idx, (mx, my, mw, mh) in enumerate(merged):
                m_yc = my + mh / 2.0
                tol = max(12.0, 0.55 * max(h, mh))
                # Same horizontal band -> expand line box
                if abs(yc - m_yc) <= tol:
                    nx0 = min(mx, x)
                    ny0 = min(my, y)
                    nx1 = max(mx + mw, x + w)
                    ny1 = max(my + mh, y + h)
                    merged[idx] = (nx0, ny0, nx1 - nx0, ny1 - ny0)
                    placed = True
                    break
            if not placed:
                merged.append((x, y, w, h))
        return sorted(merged, key=lambda b: b[1])

    if has_two_cols:
        left_boxes = [b for b in boxes if (b[0] + b[2] / 2.0) <= split_x]
        right_boxes = [b for b in boxes if (b[0] + b[2] / 2.0) > split_x]
        return _cluster_column(left_boxes) + _cluster_column(right_boxes)
    return _cluster_column(boxes)


def segment_text_lines(gray: np.ndarray) -> list[np.ndarray]:
    """Segment a preprocessed page into reading-order horizontal text-line crops (no artificial line cap)."""
    import cv2

    gh, gw = gray.shape[:2]
    inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    # Remove tiny speckle noise
    inv = cv2.morphologyEx(inv, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))

    # Connect letters into words horizontally while avoiding vertical bleed across lines
    kx = max(20, min(42, gw // 22))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 2))
    dilated = cv2.dilate(inv, horiz_kernel, iterations=1)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    word_boxes: list[tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 14 or h < 10:
            continue
        # Skip tall giant diagram frames > 38% of page height without breaking tall multi-line crops carefully
        if h > gh * 0.38 and w > gw * 0.35:
            continue
        word_boxes.append((x, y, w, h))

    merged_boxes = _merge_boxes_into_lines(word_boxes, gh, gw)
    crops: list[np.ndarray] = []
    for x, y, w, h in merged_boxes:
        pad_x = 8
        pad_y = 6
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(gw, x + w + pad_x)
        y1 = min(gh, y + h + pad_y)
        cw = x1 - x0
        ch = y1 - y0
        # Drop isolated margin specks/noise dots (< 48px wide when small) to avoid wasting TrOCR seconds on noise
        if ch >= 14 and cw >= 42:
            crops.append(gray[y0:y1, x0:x1])
    if not crops:
        for x, y, w, h in merged_boxes:
            if w >= 16 and h >= 12:
                crops.append(gray[max(0, y - 4) : min(gh, y + h + 4), max(0, x - 4) : min(gw, x + w + 4)])

    # Fallback: horizontal projection slicing if contour grouping missed sparse/faint text
    if not crops and gh >= 12 and gw >= 12:
        proj = np.sum(inv > 0, axis=1)
        min_pixels = max(5, int(gw * 0.008))
        in_line = False
        y0 = 0
        for y, val in enumerate(proj):
            if val > min_pixels and not in_line:
                in_line = True
                y0 = max(0, y - 4)
            elif (val <= min_pixels or y == len(proj) - 1) and in_line:
                in_line = False
                y1 = min(gh, y + 4)
                if y1 - y0 >= 12:
                    crops.append(gray[y0:y1, :])

    if not crops and gh >= 12 and gw >= 12:
        crops.append(gray)
    return crops


def _clean_ocr_line(raw_line: str) -> str:
    """Clean isolated TrOCR hallucinations while preserving genuine alphanumeric text & bullets."""
    txt = re.sub(r"\s+", " ", raw_line).strip()
    if not txt:
        return ""
    alnum = sum(ch.isalnum() for ch in txt)
    if alnum == 0:
        return ""
    # Suppress TrOCR empty-box artifact repeats (e.g. ". . . . ." or "0 0 0 0")
    if re.fullmatch(r"(?:[.\-_,;:'\"])\s*(?:[.\-_,;:'\"]\s*){2,}", txt):
        return ""
    return txt


def _run_tesseract(gray: np.ndarray, psm: int = 6) -> tuple[str, float]:
    """Run Tesseract OCR and compute mean word-level confidence."""
    import pytesseract

    settings = get_settings()
    if not settings.tesseract_cmd.exists():
        raise FileNotFoundError(f"Tesseract executable not found at {settings.tesseract_cmd}")
    pytesseract.pytesseract.tesseract_cmd = str(settings.tesseract_cmd)

    data = pytesseract.image_to_data(
        gray,
        config=f"--oem 1 --psm {psm}",
        output_type=pytesseract.Output.DICT,
    )
    lines_map: dict[tuple[int, int, int], list[str]] = {}
    confs: list[float] = []
    block_nums = data.get("block_num", [])
    par_nums = data.get("par_num", [])
    line_nums = data.get("line_num", [])

    for idx, (txt, conf) in enumerate(zip(data.get("text", []), data.get("conf", []))):
        t = str(txt).strip()
        try:
            c = float(conf)
        except (TypeError, ValueError):
            c = -1.0
        if t and c >= 0:
            key = (
                int(block_nums[idx]) if idx < len(block_nums) else 0,
                int(par_nums[idx]) if idx < len(par_nums) else 0,
                int(line_nums[idx]) if idx < len(line_nums) else 0,
            )
            lines_map.setdefault(key, []).append(t)
            confs.append(c)

    joined_lines = [" ".join(words) for words in lines_map.values() if words]
    joined = "\n".join(joined_lines).strip()
    if not joined:
        joined = pytesseract.image_to_string(gray, config=f"--oem 1 --psm {psm}").strip()
    avg_conf = float(np.mean(confs)) if confs else (35.0 if joined else 0.0)
    return joined, round(avg_conf, 2)


def _run_trocr_lines(
    line_crops: list[np.ndarray],
    progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> tuple[str, int, float, list[dict[str, Any]]]:
    """Run lazy-loaded TrOCR-small across ALL segmented lines with cooperative cancel & real token confidence."""
    import torch

    if cancel_check and cancel_check():
        raise ExtractionCancelledError("OCR cancelled by user.")

    proc, model = get_model_manager().get_trocr()
    pil_lines = [Image.fromarray(crop).convert("RGB") for crop in line_crops]
    texts: list[str] = []
    line_details: list[dict[str, Any]] = []
    valid_confs: list[float] = []
    total_lines = len(pil_lines)

    eos_id = getattr(proc.tokenizer, "eos_token_id", None)
    pad_id = getattr(proc.tokenizer, "pad_token_id", None)
    bos_id = getattr(proc.tokenizer, "bos_token_id", None)
    special_ids = {x for x in (eos_id, pad_id, bos_id) if x is not None}

    with torch.inference_mode():
        for i in range(0, total_lines, 8):
            if cancel_check and cancel_check():
                raise ExtractionCancelledError("OCR cancelled by user.")
            batch = pil_lines[i : i + 8]
            px = proc(images=batch, return_tensors="pt").pixel_values
            gen_out = model.generate(
                px,
                max_new_tokens=40,
                output_scores=True,
                return_dict_in_generate=True,
            )
            seqs = gen_out.sequences
            scores = gen_out.scores or ()
            decoded = proc.batch_decode(seqs, skip_special_tokens=True)

            # Compute genuine mean softmax token confidence per decoded line
            step_probs: list[np.ndarray] = []
            for step_idx, step_logits in enumerate(scores):
                probs = torch.softmax(step_logits, dim=-1)
                tok_col = seqs[:, step_idx + 1] if (step_idx + 1) < seqs.shape[1] else None
                if tok_col is None:
                    break
                gathered = probs.gather(1, tok_col.unsqueeze(1)).squeeze(1).cpu().numpy()
                step_probs.append(gathered)

            for b_idx, raw_txt in enumerate(decoded):
                line_probs: list[float] = []
                for step_idx, p_arr in enumerate(step_probs):
                    tok_id = int(seqs[b_idx, step_idx + 1].item())
                    if tok_id in special_ids:
                        if tok_id == eos_id:
                            break
                        continue
                    line_probs.append(float(p_arr[b_idx]))

                line_conf = round(float(np.mean(line_probs) * 100.0), 2) if line_probs else 35.0
                cleaned = _clean_ocr_line(raw_txt)
                if cleaned:
                    texts.append(cleaned)
                    valid_confs.append(line_conf)
                    line_details.append(
                        {
                            "line_number": len(line_details) + 1,
                            "text": cleaned,
                            "confidence": line_conf,
                            "low_confidence": line_conf < 60.0,
                        }
                    )
            if progress_cb:
                progress_cb(min(total_lines, i + len(batch)), total_lines)

    avg_conf = round(float(np.mean(valid_confs)), 2) if valid_confs else 0.0
    return "\n".join(texts).strip(), total_lines, avg_conf, line_details


def _looks_garbled_ocr_line(text: str, conf: float) -> bool:
    """Detect handwritten lines where RapidOCR SVTR emitted garbled concatenated/mixed-case tokens."""
    if conf < 78.0:
        return True
    words = text.split()
    if not words:
        return True
    suspect = 0
    for w in words:
        alpha = re.sub(r"[^A-Za-z]", "", w)
        if len(alpha) >= 8 and re.search(r"[a-z][A-Z]", alpha):
            suspect += 1
        elif len(alpha) >= 12 and not any(v in alpha.lower() for v in "aeiou"):
            suspect += 1
    return suspect >= max(1, len(words) // 3)


def _group_rapidocr_reading_order(
    raw_items: list[Any], img_w: int, img_h: int
) -> tuple[list[str], list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    """Sort RapidOCR (DBNet box, text, score) detections into reading-order lines with row bounding boxes."""
    parsed: list[dict[str, Any]] = []
    for item in raw_items:
        if not item or len(item) < 3:
            continue
        box, txt, conf = item[0], str(item[1] or "").strip(), float(item[2] or 0.0)
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        parsed.append(
            {
                "x0": x0,
                "x1": x1,
                "y0": y0,
                "y1": y1,
                "yc": (y0 + y1) / 2.0,
                "h": max(1.0, y1 - y0),
                "text": txt,
                "conf": round(conf * 100.0, 2) if conf <= 1.0 else round(conf, 2),
                "box": box,
            }
        )

    parsed.sort(key=lambda r: (r["yc"], r["x0"]))
    rows: list[list[dict[str, Any]]] = []
    for rec in parsed:
        placed = False
        for row in rows:
            ref_yc = float(np.mean([r["yc"] for r in row]))
            ref_h = float(np.mean([r["h"] for r in row]))
            if abs(rec["yc"] - ref_yc) <= max(14.0, 0.6 * max(rec["h"], ref_h)):
                row.append(rec)
                placed = True
                break
        if not placed:
            rows.append([rec])

    lines_out: list[str] = []
    details_out: list[dict[str, Any]] = []
    row_bboxes: list[tuple[int, int, int, int]] = []
    for row in rows:
        row.sort(key=lambda r: r["x0"])
        joined = " ".join(r["text"] for r in row if r["text"]).strip()
        cleaned = _clean_ocr_line(joined)
        if not cleaned:
            continue
        row_conf = round(float(np.mean([r["conf"] for r in row])), 2)
        bx0 = max(0, int(min(r["x0"] for r in row)) - 6)
        by0 = max(0, int(min(r["y0"] for r in row)) - 4)
        bx1 = min(img_w, int(max(r["x1"] for r in row)) + 6)
        by1 = min(img_h, int(max(r["y1"] for r in row)) + 4)
        lines_out.append(cleaned)
        row_bboxes.append((bx0, by0, bx1, by1))
        details_out.append(
            {
                "line_number": len(details_out) + 1,
                "text": cleaned,
                "confidence": row_conf,
                "low_confidence": row_conf < 60.0,
            }
        )
    return lines_out, details_out, row_bboxes


def extract_text_hybrid_ocr(
    image: Image.Image,
    prefer_handwritten: bool = False,
    ocr_mode: str = "fast",
    tesseract_conf_threshold: float = 65.0,
    allow_trocr_fallback: bool = True,
    line_progress_cb: Optional[Callable[[int, int], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> OCRResult:
    """Fast/Accurate CPU hybrid OCR: RapidOCR DBNet+SVTR with confidence-based TrOCR handwriting rescue."""
    try:
        if cancel_check and cancel_check():
            raise ExtractionCancelledError("OCR cancelled by user.")

        oriented = ImageOps.exif_transpose(image).convert("RGB")
        if oriented.width < 8 or oriented.height < 8:
            return OCRResult(
                text="",
                engine="failed",
                avg_confidence=0.0,
                low_confidence_warning=True,
                line_count=0,
                error_message="Image dimensions too small for OCR.",
            )

        mode = "accurate" if str(ocr_mode).lower() == "accurate" else "fast"

        # Single tight line crop: preserve TrOCR-first path for IAM single-line handwriting accuracy
        if oriented.height < 120:
            gray = preprocess_for_ocr(oriented, correct_geometry=False)
            psm = 7
            if not prefer_handwritten:
                tess_text, tess_conf = _run_tesseract(gray, psm=psm)
                if tess_conf >= tesseract_conf_threshold and sum(c.isalnum() for c in tess_text) >= 4:
                    return OCRResult(
                        text=tess_text,
                        engine="tesseract",
                        avg_confidence=tess_conf,
                        low_confidence_warning=tess_conf < 60.0,
                        line_count=max(1, len(tess_text.splitlines())),
                    )
            if allow_trocr_fallback:
                t_txt, t_cnt, t_conf, t_det = _run_trocr_lines(
                    [gray], progress_cb=line_progress_cb, cancel_check=cancel_check
                )
                if t_txt:
                    return OCRResult(
                        text=t_txt,
                        engine="trocr",
                        avg_confidence=t_conf,
                        low_confidence_warning=t_conf < 60.0,
                        line_count=t_cnt,
                        line_details=t_det,
                    )

        # Multi-line page: printed documents check Tesseract first unless prefer_handwritten=True
        if not prefer_handwritten:
            gray = preprocess_for_ocr(oriented, correct_geometry=(mode == "accurate"))
            tess_text, tess_conf = _run_tesseract(gray, psm=6)
            if tess_conf >= tesseract_conf_threshold and sum(c.isalnum() for c in tess_text) >= 12:
                return OCRResult(
                    text=tess_text,
                    engine="tesseract",
                    avg_confidence=tess_conf,
                    low_confidence_warning=tess_conf < 60.0,
                    line_count=max(1, len(tess_text.splitlines())),
                )

        if cancel_check and cancel_check():
            raise ExtractionCancelledError("OCR cancelled by user.")

        # Primary fast & ruled-paper-immune handwritten engine: RapidOCR DBNet + SVTR
        rgb_arr = np.array(oriented)
        h0, w0 = rgb_arr.shape[:2]
        max_dim = 1280 if mode == "fast" else 1550
        if max(h0, w0) > max_dim:
            import cv2

            s = float(max_dim) / float(max(h0, w0))
            rgb_arr = cv2.resize(rgb_arr, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)

        rapid = get_model_manager().get_rapidocr()
        raw_res, _ = rapid(rgb_arr)
        if raw_res:
            lines_out, details_out, row_bboxes = _group_rapidocr_reading_order(
                raw_res, rgb_arr.shape[1], rgb_arr.shape[0]
            )

            # In Accurate Mode, selectively route ONLY garbled or low-confidence lines to batched TrOCR
            used_trocr_rescue = False
            if (
                mode == "accurate"
                and allow_trocr_fallback
                and prefer_handwritten
                and lines_out
            ):
                hard_indices = [
                    idx
                    for idx, (ln_txt, det) in enumerate(zip(lines_out, details_out))
                    if _looks_garbled_ocr_line(ln_txt, float(det.get("confidence", 0.0)))
                ]
                # Bound worst-case CPU TrOCR rescue per page while replacing weakest lines cleanly
                if hard_indices:
                    import cv2

                    gray_rgb = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
                    crops: list[np.ndarray] = []
                    picked_idxs: list[int] = []
                    for idx in hard_indices[:16]:
                        x0, y0, x1, y1 = row_bboxes[idx]
                        if (x1 - x0) >= 16 and (y1 - y0) >= 10:
                            crops.append(gray_rgb[y0:y1, x0:x1])
                            picked_idxs.append(idx)
                    if crops:
                        tr_txt, _, _, tr_det = _run_trocr_lines(
                            crops, progress_cb=line_progress_cb, cancel_check=cancel_check
                        )
                        if tr_txt and tr_det:
                            used_trocr_rescue = True
                            for orig_idx, td in zip(picked_idxs, tr_det):
                                cand = td.get("text", "").strip()
                                if len(cand) >= 3 and sum(c.isalnum() for c in cand) >= 2:
                                    lines_out[orig_idx] = cand
                                    details_out[orig_idx]["text"] = cand
                                    details_out[orig_idx]["engine_rescued"] = "trocr"

            if line_progress_cb and lines_out:
                line_progress_cb(len(lines_out), len(lines_out))
            joined = "\n".join(lines_out).strip()
            alnum_cnt = sum(c.isalnum() for c in joined)
            if alnum_cnt >= 4:
                avg_conf = round(float(np.mean([d["confidence"] for d in details_out])), 2) if details_out else 65.0
                return OCRResult(
                    text=joined,
                    engine="hybrid_trocr" if used_trocr_rescue else "hybrid",
                    avg_confidence=avg_conf,
                    low_confidence_warning=avg_conf < 60.0,
                    line_count=len(lines_out),
                    line_details=details_out,
                )

        # Fallback: OpenCV geometry/illumination preprocessing + TrOCR when RapidOCR missed faint ink
        gray = preprocess_for_ocr(oriented, correct_geometry=True)
        if allow_trocr_fallback:
            lines = segment_text_lines(gray)
            t_txt, t_cnt, t_conf, t_det = _run_trocr_lines(
                lines, progress_cb=line_progress_cb, cancel_check=cancel_check
            )
            if t_txt:
                return OCRResult(
                    text=t_txt,
                    engine="trocr",
                    avg_confidence=t_conf,
                    low_confidence_warning=t_conf < 60.0,
                    line_count=t_cnt,
                    line_details=t_det,
                )

        tess_text, tess_conf = _run_tesseract(gray, psm=6)
        return OCRResult(
            text=tess_text,
            engine="hybrid" if tess_text else "failed",
            avg_confidence=tess_conf,
            low_confidence_warning=(tess_conf < 60.0) or not bool(tess_text),
            line_count=max(1, len(tess_text.splitlines())) if tess_text else 0,
        )
    except ExtractionCancelledError:
        raise
    except Exception as exc:
        return OCRResult(
            text="",
            engine="failed",
            avg_confidence=0.0,
            low_confidence_warning=True,
            line_count=0,
            error_message=f"OCR failure: {exc}",
        )
