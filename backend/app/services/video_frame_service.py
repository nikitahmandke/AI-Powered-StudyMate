"""Optional slide-change detection and Tesseract OCR for uploaded lecture videos."""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from app.services.ocr_router import _run_tesseract, preprocess_for_ocr
from app.services.text_chunker import ExtractedUnit
from app.services.youtube_service import format_timestamp


def extract_video_slide_ocr_units(
    video_path: Path,
    *,
    sample_interval_sec: float = 3.5,
    diff_threshold: float = 0.06,
    max_slides: int = 80,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> list[ExtractedUnit]:
    """Sample representative frames, skip near-duplicates, and OCR presentation slides distinctly from speech."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    units: list[ExtractedUnit] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        duration_sec = (total_frames / fps) if fps > 0 and total_frames > 0 else 0.0
        step_ms = max(1500.0, sample_interval_sec * 1000.0)

        prev_thumb: Optional[np.ndarray] = None
        prev_ocr_text = ""
        cur_ms = 500.0

        while len(units) < max_slides:
            if cancel_check and cancel_check():
                break
            if duration_sec > 0 and (cur_ms / 1000.0) > duration_sec:
                break

            cap.set(cv2.CAP_PROP_POS_MSEC, cur_ms)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray_full, (64, 36), interpolation=cv2.INTER_AREA).astype("float32") / 255.0

            # Skip blank/black frames and near-identical frames
            if float(np.std(thumb)) < 0.03:
                cur_ms += step_ms
                continue
            if prev_thumb is not None:
                mean_diff = float(np.mean(np.abs(thumb - prev_thumb)))
                if mean_diff < diff_threshold:
                    cur_ms += step_ms
                    continue
            prev_thumb = thumb

            # Run printed slide OCR via Tesseract on changed frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pre = preprocess_for_ocr(Image.fromarray(rgb), correct_geometry=False)
            ocr_txt, ocr_conf = _run_tesseract(pre, psm=6)
            clean_txt = " ".join(ocr_txt.split()).strip()
            alnum_cnt = sum(ch.isalnum() for ch in clean_txt)
            if alnum_cnt >= 22 and ocr_conf >= 42.0:
                if prev_ocr_text:
                    ratio = SequenceMatcher(None, prev_ocr_text.lower(), clean_txt.lower()).ratio()
                    if ratio >= 0.86:
                        cur_ms += step_ms
                        continue
                prev_ocr_text = clean_txt
                t_sec = round(cur_ms / 1000.0, 2)
                ts = format_timestamp(t_sec)
                units.append(
                    ExtractedUnit(
                        text=f"[Visual Slide @ {ts}]\n{ocr_txt.strip()}",
                        ref_label=f"Slide @ {ts}",
                        section_title=f"Visual Slide {ts}",
                        ocr_used=True,
                        ocr_engine="tesseract",
                        ocr_confidence=round(ocr_conf, 2),
                        start_sec=t_sec,
                        end_sec=round(t_sec + sample_interval_sec, 2),
                        source_modality="video_slide_ocr",
                    )
                )
                if progress_cb and duration_sec > 1.0:
                    pct = min(84.0, 75.0 + (t_sec / duration_sec) * 9.0)
                    progress_cb(round(pct, 1), f"extracting_slide_ocr_{ts}")

            cur_ms += step_ms
    finally:
        cap.release()

    return units
