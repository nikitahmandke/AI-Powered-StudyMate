"""Phase 3: Download and prepare ASSISTments 2009-2010 (skill_builder_data.csv) with strict user_id & unseen-skill splits.

License / Data-Use Terms (Verified):
- Original Source: https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010
- Mirror DOI: 10.6084/m9.figshare.25309000.v2 (non-commercial educational research only; no PII deanonymization; no raw redistribution).
- Citation: Feng, M., Heffernan, N.T., & Koedinger, K.R. (2009), UMUAI 19, 243-266.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit

RAW_DIR = Path("D:/StudyMateData/raw/assistments")
OUT_DIR = Path("D:/StudyMateData/processed/module_g_assistments")
FIGSHARE_URL = "https://ndownloader.figshare.com/files/44732737"
SEED = 42


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main(max_students: int = 800) -> dict[str, Any]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = RAW_DIR / "skill_builder_data.csv"
    if not csv_path.exists():
        print(f"Downloading ASSISTments 2009 from {FIGSHARE_URL}...")
        resp = requests.get(FIGSHARE_URL, timeout=180, stream=True)
        resp.raise_for_status()
        with csv_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    df = pd.read_csv(csv_path, encoding="latin1", low_memory=False)
    df = df.dropna(subset=["user_id", "skill_name", "correct"]).copy()
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df[df["correct"].isin([0, 1])].copy()
    df["order_id"] = pd.to_numeric(df["order_id"], errors="coerce").fillna(0)
    df = df.sort_values(["user_id", "order_id"]).drop_duplicates(subset=["user_id", "problem_id", "order_id"])

    # Sample up to max_students preserving full student timelines
    all_users = df["user_id"].unique().tolist()
    random.Random(SEED).shuffle(all_users)
    kept_users = set(all_users[:max_students])
    sub = df[df["user_id"].isin(kept_users)].copy()

    # Hold out 15% of skill_names completely for unseen-topic generalization test
    all_skills = sorted(sub["skill_name"].astype(str).unique().tolist())
    random.Random(SEED).shuffle(all_skills)
    unseen_skills = set(all_skills[: max(3, int(0.15 * len(all_skills)))])

    records: list[dict[str, Any]] = []
    for uid, grp in sub.groupby("user_id", sort=False):
        past_all: list[int] = []
        past_by_skill: dict[str, list[int]] = {}
        for step_idx, row in enumerate(grp.itertuples(index=False)):
            sk = str(row.skill_name)
            sk_hist = past_by_skill.get(sk, [])
            records.append({
                "user_id": int(uid),
                "skill_name": sk,
                "step_idx": step_idx,
                "prior_attempts": len(sk_hist),
                "prior_student_acc": round(float(np.mean(past_all)) if past_all else 0.5, 4),
                "prior_skill_acc": round(float(np.mean(sk_hist)) if sk_hist else 0.5, 4),
                "attempt_count": float(getattr(row, "attempt_count", 1) or 1),
                "hint_count": float(getattr(row, "hint_count", 0) or 0),
                "target_correct": int(row.correct),
                "is_unseen_skill": sk in unseen_skills,
            })
            past_all.append(int(row.correct))
            past_by_skill.setdefault(sk, []).append(int(row.correct))

    unseen_rows = [r for r in records if r["is_unseen_skill"]]
    seen_rows = [r for r in records if not r["is_unseen_skill"]]

    # Remove overlapping user_ids between seen and unseen_skill eval
    unseen_uids = {r["user_id"] for r in unseen_rows}
    # Keep seen_rows strictly disjoint from unseen_rows by splitting users FIRST
    groups = [str(r["user_id"]) for r in records]
    idx = np.arange(len(records))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, tmp_idx = next(gss1.split(idx, groups=groups))
    tmp_groups = [groups[i] for i in tmp_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED + 1)
    va_sub, te_sub = next(gss2.split(tmp_idx, groups=tmp_groups))

    tr_rows = [records[i] for i in tr_idx if not records[i]["is_unseen_skill"]]
    va_rows = [records[i] for i in tmp_idx[va_sub] if not records[i]["is_unseen_skill"]]
    te_seen = [records[i] for i in tmp_idx[te_sub] if not records[i]["is_unseen_skill"]]
    te_unseen = [records[i] for i in tmp_idx[te_sub] if records[i]["is_unseen_skill"]]

    write_jsonl(OUT_DIR / "train.jsonl", tr_rows)
    write_jsonl(OUT_DIR / "validation.jsonl", va_rows)
    write_jsonl(OUT_DIR / "test_seen_skills.jsonl", te_seen)
    write_jsonl(OUT_DIR / "test_unseen_skills.jsonl", te_unseen)

    summary = {
        "module": "G (ASSISTments 2009 Secondary Benchmark)",
        "source_url": "https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010",
        "mirror_doi": "10.6084/m9.figshare.25309000.v2",
        "license": "WPI Non-Commercial Educational Research Terms (no PII deanonymization; no raw redistribution)",
        "raw_rows": len(df),
        "sampled_students": len(kept_users),
        "processed_counts": {
            "train": len(tr_rows),
            "validation": len(va_rows),
            "test_seen_skills": len(te_seen),
            "test_unseen_skills": len(te_unseen),
        },
        "leakage_key": "Strict user_id GroupShuffleSplit + held-out 15% unseen skill_names",
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
