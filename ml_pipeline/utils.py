"""Shared utilities for StudyMate Phase 3 pilots: profiling, metrics, SVG loss curves, and checkpoint registry."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

# Bind caches & temp off C:\
os.environ.setdefault("HF_HOME", "D:/StudyMateCache/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "D:/StudyMateCache/huggingface/datasets")
os.environ.setdefault("TORCH_HOME", "D:/StudyMateCache/torch")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TEMP", "D:/StudyMateCache/temp")
os.environ.setdefault("TMP", "D:/StudyMateCache/temp")

import numpy as np
import psutil
import torch

DATA_ROOT = Path(os.environ.get("STUDYMATE_DATA_ROOT", "D:/StudyMateData"))
PROCESSED_ROOT = DATA_ROOT / "processed"
CHECKPOINTS_ROOT = DATA_ROOT / "checkpoints"
LOGS_ROOT = DATA_ROOT / "logs"
EVAL_ROOT = DATA_ROOT / "eval_reports"


def setup_runtime(cpu_threads: int = 8, seed: int = 42) -> str:
    """Configure deterministic seeds, storage dirs, and CPU/GPU device selection."""
    for p in (CHECKPOINTS_ROOT, LOGS_ROOT, EVAL_ROOT):
        p.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(cpu_threads)
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_rss_mb() -> float:
    """Return current process RSS memory in MB."""
    return round(psutil.Process().memory_info().rss / (1024 ** 2), 2)


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def save_training_artifacts(
    run_id: str,
    history: list[dict[str, Any]],
    report: dict[str, Any],
) -> dict[str, str]:
    """Save CSV logs, SVG loss curve, and JSON evaluation report on D:\\StudyMateData."""
    LOGS_ROOT.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    csv_path = LOGS_ROOT / f"{run_id}_log.csv"
    if history:
        fieldnames = list(history[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)

    svg_path = LOGS_ROOT / f"{run_id}_loss_curve.svg"
    _write_svg_loss_curve(svg_path, run_id, history)

    json_path = EVAL_ROOT / f"{run_id}_eval.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"log_csv": str(csv_path), "loss_svg": str(svg_path), "eval_json": str(json_path)}


def _write_svg_loss_curve(path: Path, title: str, history: list[dict[str, Any]]) -> None:
    """Render a lightweight dependency-free SVG plot of train/val loss trends."""
    train_pts = [(float(h.get("step", i + 1)), float(h["train_loss"])) for i, h in enumerate(history) if "train_loss" in h and h["train_loss"] is not None]
    val_pts = [(float(h.get("step", i + 1)), float(h["val_loss"])) for i, h in enumerate(history) if "val_loss" in h and h["val_loss"] is not None]
    all_pts = train_pts + val_pts
    if not all_pts:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='400' height='80'><text x='20' y='40'>No loss points logged</text></svg>", encoding="utf-8")
        return

    w, h, pad = 640, 320, 50
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    x_min, x_max = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1.0
    y_min, y_max = min(ys) * 0.95, max(ys) * 1.05 if max(ys) > 0 else 1.0
    if y_max <= y_min:
        y_max = y_min + 1.0

    def to_xy(px: float, py: float) -> str:
        sx = pad + ((px - x_min) / (x_max - x_min)) * (w - 2 * pad)
        sy = (h - pad) - ((py - y_min) / (y_max - y_min)) * (h - 2 * pad)
        return f"{sx:.1f},{sy:.1f}"

    lines = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' style='background:#ffffff;font-family:sans-serif'>",
        f"<text x='{w//2}' y='24' text-anchor='middle' font-size='14' font-weight='bold'>{title}</text>",
        f"<line x1='{pad}' y1='{h-pad}' x2='{w-pad}' y2='{h-pad}' stroke='#334155'/>",
        f"<line x1='{pad}' y1='{pad}' x2='{pad}' y2='{h-pad}' stroke='#334155'/>",
        f"<text x='{pad-6}' y='{pad+4}' text-anchor='end' font-size='10'>{y_max:.3f}</text>",
        f"<text x='{pad-6}' y='{h-pad}' text-anchor='end' font-size='10'>{y_min:.3f}</text>",
    ]
    if train_pts:
        pts = " ".join(to_xy(x, y) for x, y in train_pts)
        lines.append(f"<polyline fill='none' stroke='#2563eb' stroke-width='2' points='{pts}'/>")
    if val_pts:
        pts = " ".join(to_xy(x, y) for x, y in val_pts)
        lines.append(f"<polyline fill='none' stroke='#dc2626' stroke-width='2' points='{pts}'/>")
    lines.append(f"<text x='{w-pad}' y='42' text-anchor='end' font-size='11' fill='#2563eb'>Train Loss</text>")
    lines.append(f"<text x='{w-pad}' y='56' text-anchor='end' font-size='11' fill='#dc2626'>Val Loss</text>")
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def levenshtein_distance(seq1: list[str] | str, seq2: list[str] | str) -> int:
    """Compute exact Levenshtein edit distance for CER/WER."""
    n, m = len(seq1), len(seq2)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            cost = 0 if c1 == seq2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer_wer(preds: list[str], refs: list[str]) -> dict[str, float]:
    """Compute corpus-level Character Error Rate and Word Error Rate."""
    char_errs, char_tot = 0, 0
    word_errs, word_tot = 0, 0
    for p, r in zip(preds, refs):
        p_s, r_s = p.strip(), r.strip()
        char_errs += levenshtein_distance(p_s, r_s)
        char_tot += max(1, len(r_s))
        p_w, r_w = p_s.split(), r_s.split()
        word_errs += levenshtein_distance(p_w, r_w)
        word_tot += max(1, len(r_w))
    return {
        "cer": round(char_errs / max(1, char_tot), 4),
        "wer": round(word_errs / max(1, word_tot), 4),
    }


def compute_rouge_l_f1(pred: str, ref: str) -> float:
    """Compute token-level ROUGE-L F1 score."""
    p_toks = pred.lower().split()
    r_toks = ref.lower().split()
    if not p_toks or not r_toks:
        return 0.0
    m, n = len(p_toks), len(r_toks)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if p_toks[i - 1] == r_toks[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return (2 * prec * rec) / (prec + rec)


class MemoryTimer:
    """Context manager measuring wall-clock seconds and peak RSS MB."""

    def __init__(self) -> None:
        self.start_time = 0.0
        self.start_ram = 0.0
        self.peak_ram = 0.0
        self.elapsed_sec = 0.0

    def __enter__(self) -> "MemoryTimer":
        self.start_time = time.perf_counter()
        self.start_ram = get_rss_mb()
        self.peak_ram = self.start_ram
        return self

    def sample(self) -> None:
        self.peak_ram = max(self.peak_ram, get_rss_mb())

    def __exit__(self, *args) -> None:
        self.sample()
        self.elapsed_sec = round(time.perf_counter() - self.start_time, 2)
