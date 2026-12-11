"""Module I: Local CPU INT8 Whisper speech-to-text transcription with FFmpeg audio extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
from typing import Any, Callable, Optional
import uuid

from app.core.config import get_settings
from app.services.model_loader import get_model_manager
from app.services.text_chunker import ExtractedUnit
from app.services.youtube_service import group_segments_into_units


class TranscriptionCancelledError(RuntimeError):
    """Raised when a user cancels an active transcription job cooperatively."""


@dataclass
class TranscriptionResult:
    units: list[ExtractedUnit]
    segments: list[dict[str, Any]]
    detected_language: str
    language_probability: float
    duration_sec: float
    model_size: str


def extract_wav_with_ffmpeg(src_path: Path, dst_wav_path: Path, max_duration_sec: int | None = None) -> Path:
    """Convert any supported audio/video file into a 16 kHz mono WAV track for Whisper."""
    import imageio_ffmpeg

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    dst_wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(src_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
    ]
    if max_duration_sec and max_duration_sec > 0:
        cmd.extend(["-t", str(int(max_duration_sec))])
    cmd.append(str(dst_wav_path))

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if proc.returncode != 0 or not dst_wav_path.exists() or dst_wav_path.stat().st_size == 0:
        err_tail = (proc.stderr or "")[-400:].strip()
        raise RuntimeError(f"FFmpeg audio extraction failed (possibly no audio stream): {err_tail}")
    return dst_wav_path


def transcribe_lecture_media(
    media_path: Path,
    *,
    model_size: str = "base",
    language: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> TranscriptionResult:
    """Transcribe local audio/video lecture via lazy-loaded faster-whisper INT8 and return timestamped units."""
    settings = get_settings()
    max_sec = settings.max_media_duration_minutes * 60
    tmp_wav = settings.temp_dir / f"whisper_{uuid.uuid4().hex[:12]}.wav"

    lang_arg = None if not language or language.lower() == "auto" else language.lower().strip()

    try:
        if cancel_check and cancel_check():
            raise TranscriptionCancelledError("Transcription cancelled before audio extraction.")
        if progress_cb:
            progress_cb(12.0, "extracting_audio_track_via_ffmpeg")
        extract_wav_with_ffmpeg(media_path, tmp_wav, max_duration_sec=max_sec)

        if cancel_check and cancel_check():
            raise TranscriptionCancelledError("Transcription cancelled before loading Whisper.")
        if progress_cb:
            progress_cb(22.0, f"loading_whisper_{model_size}_int8")
        whisper_model = get_model_manager().get_whisper(model_size=model_size)

        if progress_cb:
            progress_cb(28.0, "transcribing_speech_segments")
        seg_iter, info = whisper_model.transcribe(
            str(tmp_wav),
            language=lang_arg,
            beam_size=5 if model_size == "base" else 3,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        det_lang = str(getattr(info, "language", lang_arg or "en") or "en")
        lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0)

        segments: list[dict[str, Any]] = []
        last_pct = 28.0
        for seg in seg_iter:
            if cancel_check and cancel_check():
                raise TranscriptionCancelledError("Transcription cancelled by user.")
            txt = str(getattr(seg, "text", "") or "").strip()
            if txt:
                s_sec = float(getattr(seg, "start", 0.0))
                e_sec = float(getattr(seg, "end", s_sec))
                segments.append({"start": s_sec, "end": e_sec, "text": txt})
                if progress_cb and duration > 1.0:
                    pct = min(74.0, 28.0 + (e_sec / duration) * 46.0)
                    if pct - last_pct >= 4.0:
                        last_pct = pct
                        progress_cb(round(pct, 1), f"transcribing_{int(e_sec)}s_of_{int(duration)}s")

        if not segments:
            raise ValueError("No speech segments detected in uploaded lecture audio.")

        units = group_segments_into_units(segments, source_modality="transcript_spoken")
        return TranscriptionResult(
            units=units,
            segments=segments,
            detected_language=det_lang,
            language_probability=round(lang_prob, 4),
            duration_sec=round(duration or max(s["end"] for s in segments), 2),
            model_size=model_size,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)
