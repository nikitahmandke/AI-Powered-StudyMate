"""Text cleaning, prompt-injection sanitization, and citation-preserving intelligent chunking."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Optional


INJECTION_PATTERNS = [
    re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|system\|>", re.IGNORECASE),
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"^\s*(?:system|assistant)\s*:\s*", re.IGNORECASE | re.MULTILINE),
]


@dataclass
class ExtractedUnit:
    """Raw extracted text unit tied to a physical page, slide, timestamp segment, or document section."""

    text: str
    ref_label: str
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    section_title: Optional[str] = None
    ocr_used: bool = False
    ocr_engine: str = "none"
    ocr_confidence: Optional[float] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    source_modality: str = "text"


@dataclass
class TextChunk:
    chunk_index: int
    text: str
    token_count: int
    ref_label: str
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    section_title: Optional[str] = None
    injection_sanitized: bool = False
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    source_modality: str = "text"
    ocr_confidence: Optional[float] = None


def clean_extracted_text(raw: str, sanitize_directives: bool = False) -> tuple[str, bool]:
    """Normalize Unicode, fix line-break hyphenation, and optionally neutralize injection tokens for prompts."""
    if not raw:
        return "", False

    text = unicodedata.normalize("NFKC", raw)
    # Re-join words broken by PDF hyphenated line wraps (e.g., "algor-\nithm" -> "algorithm")
    text = re.sub(r"([A-Za-z])-\s*\r?\n\s*([A-Za-z])", r"\1\2", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive blank lines and spaces while preserving paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    has_directive = False
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            has_directive = True
            if sanitize_directives:
                text = pat.sub("[FILTERED_DIRECTIVE]", text)

    return text, has_directive


def _split_segments(text: str) -> list[str]:
    """Split text into paragraph/sentence segments preserving structure cleanly."""
    blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
    segments: list[str] = []
    for blk in blocks:
        if len(blk.split()) <= 180 or "|" in blk or blk.count("\n") >= 3:
            segments.append(blk)
        else:
            sents = [p.strip() for p in re.split(r"(?<=[.!?])\s+", blk) if p.strip()]
            segments.extend(sents or [blk])
    return segments


def chunk_extracted_units(
    units: list[ExtractedUnit],
    target_words: int = 340,
    overlap_words: int = 48,
    min_chunk_chars: int = 25,
) -> list[TextChunk]:
    """Structure-aware chunking strictly preserving page, slide, section title, and table readability."""
    chunks: list[TextChunk] = []
    chunk_idx = 0

    def _emit(body_text: str, unit: ExtractedUnit, sanitized: bool) -> None:
        nonlocal chunk_idx
        body_clean = body_text.strip()
        if len(body_clean) < min_chunk_chars:
            return
        if unit.section_title:
            sec = unit.section_title.strip()
            if sec and not body_clean.lower().startswith(sec.lower()[: min(24, len(sec))]):
                body_clean = f"{sec}\n{body_clean}"
        chunks.append(
            TextChunk(
                chunk_index=chunk_idx,
                text=body_clean,
                token_count=len(body_clean.split()),
                ref_label=unit.ref_label,
                page_number=unit.page_number,
                slide_number=unit.slide_number,
                section_title=unit.section_title,
                injection_sanitized=sanitized,
                start_sec=unit.start_sec,
                end_sec=unit.end_sec,
                source_modality=unit.source_modality,
                ocr_confidence=unit.ocr_confidence,
            )
        )
        chunk_idx += 1

    for unit in units:
        cleaned, sanitized = clean_extracted_text(unit.text)
        if len(cleaned) < min_chunk_chars:
            continue

        if len(cleaned.split()) <= target_words:
            _emit(cleaned, unit, sanitized)
            continue

        sentences = _split_segments(cleaned)
        if not sentences:
            continue

        cur_sents: list[str] = []
        cur_words = 0

        for sent in sentences:
            s_words = len(sent.split())
            if s_words > target_words:
                if cur_sents:
                    _emit("\n".join(cur_sents), unit, sanitized)
                    cur_sents, cur_words = [], 0

                # Prefer line-level splitting first so tables/lists don't scramble across arbitrary word cuts
                lines = [ln.strip() for ln in sent.splitlines() if ln.strip()]
                if len(lines) > 1:
                    ln_buf: list[str] = []
                    ln_words = 0
                    for ln in lines:
                        lw = len(ln.split())
                        if ln_words + lw > target_words and ln_buf:
                            _emit("\n".join(ln_buf), unit, sanitized)
                            ln_buf = ln_buf[-2:] if len(ln_buf) > 2 else []
                            ln_words = sum(len(x.split()) for x in ln_buf)
                        ln_buf.append(ln)
                        ln_words += lw
                    if ln_buf:
                        _emit("\n".join(ln_buf), unit, sanitized)
                else:
                    words = sent.split()
                    step = max(1, target_words - overlap_words)
                    for start in range(0, len(words), step):
                        _emit(" ".join(words[start : start + target_words]), unit, sanitized)
                        if start + target_words >= len(words):
                            break
                continue

            if cur_words + s_words > target_words and cur_sents:
                _emit("\n".join(cur_sents), unit, sanitized)
                ov_sents: list[str] = []
                ov_w = 0
                for prev in reversed(cur_sents):
                    pw = len(prev.split())
                    if ov_w + pw > overlap_words and ov_sents:
                        break
                    ov_sents.insert(0, prev)
                    ov_w += pw
                cur_sents = ov_sents
                cur_words = ov_w

            cur_sents.append(sent)
            cur_words += s_words

        if cur_sents:
            _emit("\n".join(cur_sents), unit, sanitized)

    return chunks
