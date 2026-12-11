"""Compliant YouTube lecture transcript acquisition, SRT/VTT/paste fallback, rolling-caption cleanup, and timestamped chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import requests
from sqlalchemy.orm import Session
from youtube_transcript_api import YouTubeTranscriptApi

from app.db.models import Document, DocumentChunk
from app.services.classifier_service import classify_material_text
from app.services.text_chunker import ExtractedUnit, chunk_extracted_units

_ALLOWED_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_STAGE_NOISE_RE = re.compile(r"\[(?:music|applause|laughter|cheering|silence|inaudible|sound)\]", re.IGNORECASE)
_TIMESTAMP_RANGE_RE = re.compile(
    r"(?P<s>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)\s*-->\s*(?P<e>(?:\d{1,2}:)?\d{1,2}:\d{2}(?:[.,]\d{1,3})?)"
)
_INLINE_TS_RE = re.compile(r"^\[?(?P<ts>(?:\d{1,2}:)?\d{1,2}:\d{2})\]?\s*(?P<txt>.+)$")


@dataclass
class YouTubeTrackInfo:
    language_code: str
    language_name: str
    is_generated: bool


@dataclass
class YouTubePreviewResult:
    video_id: str
    canonical_url: str
    title: str
    author_name: Optional[str] = None
    thumbnail_url: Optional[str] = None
    captions_available: bool = False
    available_languages: list[YouTubeTrackInfo] = field(default_factory=list)
    fallback_required: bool = False
    fallback_reason: Optional[str] = None


def extract_youtube_video_id(url: str) -> str:
    """Strictly parse and validate a YouTube lecture URL and return its 11-character video ID."""
    raw = (url or "").strip()
    if not raw:
        raise ValueError("Please provide a YouTube video URL.")
    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host not in _ALLOWED_YT_HOSTS:
        raise ValueError("Invalid URL: only standard youtube.com or youtu.be video URLs are supported.")

    vid: Optional[str] = None
    if host.endswith("youtu.be"):
        parts = [p for p in parsed.path.split("/") if p]
        vid = parts[0] if parts else None
    elif parsed.path == "/watch":
        qs = parse_qs(parsed.query)
        vid = (qs.get("v") or [None])[0]
    else:
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live", "v"}:
            vid = parts[1]

    if not vid or not _YT_ID_RE.match(vid):
        raise ValueError("Could not extract a valid 11-character YouTube video ID from URL.")
    return vid


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


def _parse_ts_to_sec(ts_str: str) -> float:
    clean = ts_str.strip().replace(",", ".")
    parts = clean.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def fetch_oembed_metadata(video_id: str) -> dict[str, Any]:
    """Fetch public YouTube oEmbed metadata cleanly without scraping or auth bypass."""
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    try:
        resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": canonical, "format": "json"},
            timeout=8,
        )
        if resp.status_code == 200:
            data = resp.json()
            return {
                "title": str(data.get("title") or f"YouTube Lecture ({video_id})"),
                "author_name": data.get("author_name"),
                "thumbnail_url": data.get("thumbnail_url"),
            }
    except Exception:
        pass
    return {"title": f"YouTube Lecture ({video_id})", "author_name": None, "thumbnail_url": None}


def preview_youtube_lecture(url: str) -> YouTubePreviewResult:
    """Inspect public oEmbed metadata and permitted caption tracks via youtube-transcript-api."""
    vid = extract_youtube_video_id(url)
    canonical = f"https://www.youtube.com/watch?v={vid}"
    meta = fetch_oembed_metadata(vid)

    tracks: list[YouTubeTrackInfo] = []
    fallback_reason: Optional[str] = None
    try:
        api = YouTubeTranscriptApi()
        t_list = api.list(vid)
        for tr in t_list:
            tracks.append(
                YouTubeTrackInfo(
                    language_code=str(tr.language_code),
                    language_name=str(tr.language),
                    is_generated=bool(tr.is_generated),
                )
            )
    except Exception as exc:
        err_name = type(exc).__name__
        fallback_reason = (
            f"Accessible permitted captions are unavailable for this video ({err_name}). "
            "You may upload an authorized .SRT/.VTT caption file, paste the lecture transcript, "
            "or upload an authorized audio/video file for local Whisper transcription."
        )

    if not tracks and not fallback_reason:
        fallback_reason = (
            "No caption tracks were found for this video. Please upload an authorized transcript, "
            "paste transcript text, or upload an authorized local audio/video file."
        )

    return YouTubePreviewResult(
        video_id=vid,
        canonical_url=canonical,
        title=meta["title"],
        author_name=meta.get("author_name"),
        thumbnail_url=meta.get("thumbnail_url"),
        captions_available=bool(tracks),
        available_languages=tracks,
        fallback_required=not bool(tracks),
        fallback_reason=fallback_reason,
    )


def _clean_caption_snippet(raw_text: str) -> str:
    txt = html.unescape(raw_text or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = _STAGE_NOISE_RE.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


_CTA_TAIL_RE = re.compile(
    r"(?:please\s+be\s+kind\s+enough\s+to\s+like|comment\s+any\s+of\s+your\s+doubts|"
    r"post\s+them\s+in\s+the\s+comment\s+section|subscribe\s+to\s+(?:our|any|my|this)|"
    r"press\s+the\s+bell\s+icon|look\s+out\s+for\s+more\s+videos\s+in\s+(?:our|my)\s+playlist|"
    r"meet\s+you\s+in\s+the\s+next\s+session|happy\s+learning\b).*$",
    re.IGNORECASE,
)
_SPOKEN_FILLER_RE = re.compile(
    r"\b(?:hello\s+everyone\s+welcome\s+(?:back\s+)?to\s+[^,.!?]{0,45}|"
    r"so\s+guys|you\s+guys|alright\s+guys|without\s+any\s+delay\s+let\s+me)\b",
    re.IGNORECASE,
)
_DISCOURSE_BREAK_RE = re.compile(
    r"\s+(?=(?:now\s+let(?:'s|\s+us)\s+discuss|moving\s+on\s+to|the\s+primary\s+purpose|"
    r"so\s+in\s+simple\s+terms|for\s+example|apart\s+from\s+this|first\s+to\s+begin\s+with|"
    r"let(?:'s|\s+us)\s+begin\s+by|so\s+basically|as\s+a\s+result|finally\s+when|"
    r"the\s+first\s+phase\s+is|the\s+next\s+phase\s+is)\b)",
    re.IGNORECASE,
)


def clean_and_punctuate_caption_text(raw: str) -> str:
    """Clean conversational YouTube filler/CTA tails and restore sentence boundaries on unpunctuated captions."""
    txt = _clean_caption_snippet(raw)
    txt = _SPOKEN_FILLER_RE.sub(" ", txt)
    txt = _CTA_TAIL_RE.sub(" ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""
    # Restore period boundaries before discourse markers ONLY when long and mostly unpunctuated
    words_cnt = len(txt.split())
    if words_cnt >= 35 and txt.count(".") <= max(0, words_cnt // 70):
        txt = _DISCOURSE_BREAK_RE.sub(". ", txt)
    txt = re.sub(r"\s*\.\s*\.", ".", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt and txt[-1] not in ".!?":
        txt += "."
    return txt


def is_low_value_promo_segment(text: str) -> bool:
    """Return True if segment consists mostly of channel greeting or outro subscribe/like pleas."""
    low = text.lower()
    promo_hits = sum(
        1
        for kw in (
            "subscribe", "comment section", "like this video", "bell icon",
            "next session", "happy learning", "playlist", "hope this session was informative",
        )
        if kw in low
    )
    return promo_hits >= 2 and len(text.split()) < 160


def _deduplicate_rolling_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove repeated rolling auto-caption overlap suffixes/prefixes while preserving timestamps."""
    cleaned: list[dict[str, Any]] = []
    prev_words: list[str] = []

    for seg in segments:
        txt = _clean_caption_snippet(str(seg.get("text") or ""))
        if not txt:
            continue
        words = txt.split()
        # Strip overlap where start of current line repeats suffix of previous line
        overlap_k = 0
        max_k = min(len(prev_words), len(words), 10)
        for k in range(max_k, 1, -1):
            if [w.lower() for w in prev_words[-k:]] == [w.lower() for w in words[:k]]:
                overlap_k = k
                break
        if overlap_k > 0:
            words = words[overlap_k:]
        if not words:
            continue
        dedup_txt = " ".join(words)
        if cleaned and dedup_txt.lower() == cleaned[-1]["text"].lower():
            continue
        start_s = float(seg.get("start", 0.0))
        dur_s = float(seg.get("duration", 0.0))
        end_s = float(seg.get("end", start_s + max(1.0, dur_s)))
        cleaned.append({"start": start_s, "end": end_s, "text": dedup_txt})
        prev_words = (prev_words + words)[-24:]
    return cleaned


def group_segments_into_units(
    segments: list[dict[str, Any]],
    *,
    source_modality: str,
    target_words: int = 240,
    max_segment_sec: float = 120.0,
) -> list[ExtractedUnit]:
    """Combine clean timestamped segments into coherent 180-300 word ExtractedUnits with start/end timestamps."""
    deduped = _deduplicate_rolling_segments(segments)
    if not deduped:
        return []

    units: list[ExtractedUnit] = []
    buf_texts: list[str] = []
    buf_words = 0
    blk_start: Optional[float] = None
    blk_end: float = 0.0

    def _flush() -> None:
        nonlocal buf_texts, buf_words, blk_start, blk_end
        if not buf_texts or blk_start is None:
            return
        body = clean_and_punctuate_caption_text(" ".join(buf_texts))
        if body and not is_low_value_promo_segment(body):
            ts_lbl = format_timestamp(blk_start)
            units.append(
                ExtractedUnit(
                    text=body,
                    ref_label=f"@ {ts_lbl}",
                    section_title=f"Transcript {ts_lbl}",
                    start_sec=round(blk_start, 2),
                    end_sec=round(max(blk_start, blk_end), 2),
                    source_modality=source_modality,
                )
            )
        buf_texts = []
        buf_words = 0
        blk_start = None
        blk_end = 0.0

    for seg in deduped:
        w_cnt = len(seg["text"].split())
        if blk_start is None:
            blk_start = seg["start"]
        if buf_texts and ((buf_words + w_cnt > target_words) or (seg["end"] - blk_start > max_segment_sec)):
            _flush()
            blk_start = seg["start"]
        buf_texts.append(seg["text"])
        buf_words += w_cnt
        blk_end = max(blk_end, seg["end"])

    _flush()
    return units


def parse_srt_or_vtt_segments(raw_text: str) -> list[dict[str, Any]]:
    """Parse SRT or WebVTT subtitles into timestamped segments."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n{2,}", text)
    segments: list[dict[str, Any]] = []

    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
            continue
        ts_idx = -1
        ts_match = None
        for idx, ln in enumerate(lines[:3]):
            m = _TIMESTAMP_RANGE_RE.search(ln)
            if m:
                ts_idx = idx
                ts_match = m
                break
        if ts_match is None:
            continue
        s_sec = _parse_ts_to_sec(ts_match.group("s"))
        e_sec = _parse_ts_to_sec(ts_match.group("e"))
        body = " ".join(lines[ts_idx + 1 :]).strip()
        if body:
            segments.append({"start": s_sec, "end": max(s_sec, e_sec), "text": body})

    if segments:
        return segments

    # Fallback: parse inline "[MM:SS] text" lines or plain lines
    plain_segs: list[dict[str, Any]] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        m = _INLINE_TS_RE.match(s)
        if m:
            sec = _parse_ts_to_sec(m.group("ts"))
            plain_segs.append({"start": sec, "end": sec + 5.0, "text": m.group("txt")})
    return plain_segs


def create_transcript_document(
    db: Session,
    *,
    user_id: str,
    subject_id: Optional[str],
    title: str,
    doc_format: str,
    units: list[ExtractedUnit],
    source_url: Optional[str] = None,
    external_id: Optional[str] = None,
    media_duration_sec: Optional[float] = None,
    transcript_language: Optional[str] = None,
    transcript_source: str = "youtube_captions",
    storage_dir: Optional[Path] = None,
    media_meta: Optional[dict[str, Any]] = None,
) -> Document:
    """Create Document + DocumentChunk records with optional local Hindi->English translation preserving originals."""
    from app.services.multilingual_service import (
        detect_script_language,
        translate_hi_to_en_text,
        unload_translator,
    )

    chunks_raw = chunk_extracted_units(units, min_chunk_chars=15)
    if not chunks_raw:
        raise ValueError("Transcript produced zero usable text chunks.")

    meta_dict: dict[str, Any] = dict(media_meta or {})
    original_blocks: list[dict[str, Any]] = []
    translated_any = False

    chunks = list(chunks_raw)
    combined_sample = "\n".join(c.text for c in chunks_raw[:4])
    detected_script = detect_script_language(combined_sample)
    if detected_script in {"hi", "hi-en"}:
        try:
            for c in chunks:
                orig_txt = c.text
                if detect_script_language(orig_txt) in {"hi", "hi-en"}:
                    en_txt = clean_and_punctuate_caption_text(translate_hi_to_en_text(orig_txt))
                    original_blocks.append(
                        {
                            "ref_label": c.ref_label,
                            "start_sec": c.start_sec,
                            "end_sec": c.end_sec,
                            "original_text": orig_txt,
                            "translated_text": en_txt,
                        }
                    )
                    if en_txt:
                        c.text = en_txt
                        c.token_count = len(en_txt.split())
                        translated_any = True
        finally:
            unload_translator()

    if translated_any:
        meta_dict["translated_to_english"] = True
        meta_dict["detected_script"] = detected_script
        meta_dict["original_blocks"] = original_blocks
        if not transcript_language or transcript_language == "auto":
            transcript_language = detected_script
    else:
        for c in chunks:
            cleaned = clean_and_punctuate_caption_text(c.text)
            if cleaned:
                c.text = cleaned
                c.token_count = len(cleaned.split())

    joined_norm = "\n".join(c.text for c in chunks)
    hash_seed = f"{external_id or ''}|{transcript_language or ''}|{joined_norm}"
    content_hash = hashlib.sha256(hash_seed.encode("utf-8")).hexdigest()

    # Preserve original raw transcript (including Hindi original if translated) on disk for safe reindexing
    save_path = ""
    if storage_dir is not None:
        storage_dir.mkdir(parents=True, exist_ok=True)
        txt_file = storage_dir / f"{content_hash[:16]}_transcript.txt"
        raw_dump = "\n".join(
            f"{c.ref_label}\n{ob['original_text'] if i < len(original_blocks) else c.text}"
            for i, c in enumerate(chunks)
            for ob in ([original_blocks[i]] if i < len(original_blocks) else [{}])
        )
        txt_file.write_text(raw_dump, encoding="utf-8")
        save_path = str(txt_file)

    sample_text = "\n".join(c.text for c in chunks[:4])
    cls_res = classify_material_text(
        text=sample_text,
        doc_format="txt",
        filename=title,
        ocr_used=False,
    )

    dur = media_duration_sec
    if dur is None:
        ends = [c.end_sec for c in chunks if c.end_sec is not None]
        dur = max(ends) if ends else None

    doc = Document(
        user_id=user_id,
        subject_id=subject_id,
        original_filename=title[:255],
        storage_path=save_path or f"transcript://{external_id or content_hash[:16]}",
        mime_type="text/plain",
        doc_format=doc_format,
        sha256_hash=content_hash,
        material_type=f"{cls_res.material_type}:{cls_res.predicted_subject}",
        classification_confidence=cls_res.confidence,
        ocr_used=False,
        source_url=source_url,
        external_id=external_id,
        media_duration_sec=dur,
        transcript_language=transcript_language,
        transcript_source=transcript_source,
        media_meta_json=json.dumps(meta_dict, ensure_ascii=False) if meta_dict else None,
        status="extracted",
    )
    db.add(doc)
    db.flush()

    for c in chunks:
        db.add(
            DocumentChunk(
                document_id=doc.id,
                user_id=user_id,
                chunk_index=c.chunk_index,
                page_number=c.page_number,
                slide_number=c.slide_number,
                section_title=c.section_title,
                start_sec=c.start_sec,
                end_sec=c.end_sec,
                source_modality=c.source_modality,
                ocr_confidence=c.ocr_confidence,
                text_content=c.text,
                token_count=c.token_count,
                chroma_id=f"{doc.id}_c{c.chunk_index:04d}",
            )
        )
    db.commit()
    db.refresh(doc)
    return doc


def fetch_and_prepare_youtube_lecture(
    db: Session,
    *,
    user_id: str,
    url: str,
    subject_id: Optional[str] = None,
    language_code: Optional[str] = None,
    storage_dir: Optional[Path] = None,
) -> tuple[Document, YouTubePreviewResult]:
    """Fetch accessible permitted YouTube captions, chunk with timestamps, and create Document."""
    preview = preview_youtube_lecture(url)
    if not preview.captions_available:
        raise PermissionError(
            preview.fallback_reason
            or "Permitted captions are unavailable for this YouTube video. Use SRT/VTT upload or pasted transcript fallback."
        )

    preferred_langs = [language_code] if language_code else []
    for tr in preview.available_languages:
        if tr.language_code not in preferred_langs:
            preferred_langs.append(tr.language_code)

    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(preview.video_id, languages=preferred_langs)
        raw_snippets = [
            {
                "start": float(getattr(item, "start", 0.0)),
                "duration": float(getattr(item, "duration", 0.0)),
                "text": str(getattr(item, "text", "")),
            }
            for item in fetched
        ]
        used_lang = getattr(fetched, "language_code", None) or preferred_langs[0]
    except Exception as exc:
        raise PermissionError(
            f"Unable to retrieve permitted captions ({type(exc).__name__}). "
            "Please upload an authorized .SRT/.VTT file or paste the lecture transcript instead."
        ) from exc

    units = group_segments_into_units(raw_snippets, source_modality="youtube_caption")
    if not units:
        raise ValueError("Caption track contained no usable educational text.")

    doc = create_transcript_document(
        db=db,
        user_id=user_id,
        subject_id=subject_id,
        title=preview.title,
        doc_format="youtube",
        units=units,
        source_url=preview.canonical_url,
        external_id=preview.video_id,
        transcript_language=used_lang,
        transcript_source="youtube_captions",
        storage_dir=storage_dir,
        media_meta={
            "video_id": preview.video_id,
            "author_name": preview.author_name,
            "thumbnail_url": preview.thumbnail_url,
        },
    )
    return doc, preview
