"""Phase 2: Automated public dataset acquisition, preprocessing, and leakage-free splitting.

All raw downloads, HuggingFace caches, and processed splits are stored strictly on D:\\.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Bind caches to D:\ BEFORE importing huggingface/datasets
os.environ.setdefault("HF_HOME", "D:/StudyMateCache/huggingface")
os.environ.setdefault("HF_DATASETS_CACHE", "D:/StudyMateCache/huggingface/datasets")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TORCH_HOME", "D:/StudyMateCache/torch")
os.environ.setdefault("TEMP", "D:/StudyMateCache/temp")
os.environ.setdefault("TMP", "D:/StudyMateCache/temp")

import numpy as np
import pandas as pd
import requests
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

RAW_ROOT = Path("D:/StudyMateData/raw")
PROCESSED_ROOT = Path("D:/StudyMateData/processed")
SEED = 42


def norm_text(text: str) -> str:
    return " ".join(str(text).lower().split())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def group_split_3way(
    rows: list[dict[str, Any]],
    group_key: str,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = SEED,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split rows into train/val/test strictly disjoint on group_key."""
    if not rows:
        return [], [], []
    groups = [str(r[group_key]) for r in rows]
    idx = np.arange(len(rows))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    train_idx, temp_idx = next(gss1.split(idx, groups=groups))

    temp_groups = [groups[i] for i in temp_idx]
    rel_test = test_ratio / (val_ratio + test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
    val_sub, test_sub = next(gss2.split(temp_idx, groups=temp_groups))

    val_idx = temp_idx[val_sub]
    test_idx = temp_idx[test_sub]
    return (
        [rows[i] for i in train_idx],
        [rows[i] for i in val_idx],
        [rows[i] for i in test_idx],
    )


def prepare_module_a_iam(max_train: int = 2000, max_val: int = 400, max_test: int = 800) -> dict[str, Any]:
    """Module A: Teklia/IAM-line handwritten OCR (official writer-disjoint splits)."""
    out_dir = PROCESSED_ROOT / "module_a_iam"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("Teklia/IAM-line")
    limits = {"train": max_train, "validation": max_val, "test": max_test}
    split_counts: dict[str, int] = {}
    raw_counts: dict[str, int] = {}

    # Track hashes across splits to guarantee zero duplicate text leakage
    seen_hashes: set[str] = set()
    for split_name, limit in limits.items():
        if split_name not in ds:
            continue
        split_ds = ds[split_name]
        raw_counts[split_name] = len(split_ds)
        indices = list(range(len(split_ds)))
        random.Random(SEED).shuffle(indices)

        rows = []
        for idx in indices:
            if len(rows) >= limit:
                break
            item = split_ds[idx]
            txt = str(item.get("text", "")).strip()
            if not txt:
                continue
            h = text_hash(txt)
            # Keep IAM official split intact; skip exact duplicate transcriptions across splits
            if split_name != "train" and h in seen_hashes:
                continue
            seen_hashes.add(h)
            img_path = img_dir / f"{split_name}_{idx:05d}.png"
            if not img_path.exists():
                item["image"].save(img_path, format="PNG")
            rows.append({
                "id": f"iam_{split_name}_{idx}",
                "split": split_name,
                "image_path": str(img_path),
                "text": txt,
                "text_hash": h,
            })
        write_jsonl(out_dir / f"{split_name}.jsonl", rows)
        split_counts[split_name] = len(rows)

    return {
        "module": "A (Handwritten OCR)",
        "dataset": "Teklia/IAM-line",
        "source_url": "https://huggingface.co/datasets/Teklia/IAM-line",
        "license": "HF: mit (Original IAM Database: Non-commercial academic research)",
        "raw_counts": raw_counts,
        "processed_counts": split_counts,
        "leakage_key": "IAM official writer-disjoint splits + exact transcription dedup",
        "output_dir": str(out_dir),
    }


def prepare_module_b_classifier() -> dict[str, Any]:
    """Module B: Academic subject classification (cais/mmlu CS/STEM + ccdv/arxiv-classification)."""
    out_dir = PROCESSED_ROOT / "module_b_classifier"
    out_dir.mkdir(parents=True, exist_ok=True)

    mmlu_subsets = {
        "college_computer_science": "computer_science",
        "high_school_computer_science": "computer_science",
        "computer_security": "cyber_security",
        "machine_learning": "ai_ml",
        "electrical_engineering": "engineering",
        "college_mathematics": "mathematics",
        "conceptual_physics": "physics",
    }

    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    raw_mmlu = 0

    for subset, label in mmlu_subsets.items():
        ds = load_dataset("cais/mmlu", subset)
        for sp in ds.keys():
            raw_mmlu += len(ds[sp])
            for i, item in enumerate(ds[sp]):
                q = str(item.get("question", "")).strip()
                choices = " ".join(str(c) for c in item.get("choices", []))
                txt = f"{q} {choices}".strip()
                if len(txt) < 20:
                    continue
                h = text_hash(txt)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                rows.append({
                    "id": f"mmlu_{subset}_{sp}_{i}",
                    "text": txt,
                    "label": label,
                    "source": f"cais/mmlu/{subset}",
                    "group_id": f"mmlu_{h[:16]}",
                    "text_hash": h,
                })

    # Stream balanced sample from ccdv/arxiv-classification (avoid downloading ~2GB full archive)
    arxiv_ds = load_dataset("ccdv/arxiv-classification", split="train", streaming=True, trust_remote_code=True)
    label_names = arxiv_ds.features["label"].names if hasattr(arxiv_ds.features["label"], "names") else None
    per_class_cap = 300
    class_counts: dict[str, int] = defaultdict(int)
    raw_arxiv_scanned = 0
    for i, item in enumerate(arxiv_ds):
        raw_arxiv_scanned += 1
        lbl_idx = item["label"]
        lbl_name = label_names[lbl_idx] if label_names else f"arxiv_{lbl_idx}"
        if class_counts[lbl_name] >= per_class_cap:
            if all(v >= per_class_cap for v in class_counts.values()) and len(class_counts) >= 11:
                break
            if raw_arxiv_scanned > 15000:
                break
            continue
        snippet = str(item.get("text", "")).strip()[:1500]
        if len(snippet) < 80:
            continue
        h = text_hash(snippet)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        class_counts[lbl_name] += 1
        rows.append({
            "id": f"arxiv_{i}",
            "text": snippet,
            "label": f"arxiv_{lbl_name}",
            "source": "ccdv/arxiv-classification",
            "group_id": f"arxiv_{h[:16]}",
            "text_hash": h,
        })

    train, val, test = group_split_3way(rows, group_key="group_id", val_ratio=0.15, test_ratio=0.15)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "validation.jsonl", val)
    write_jsonl(out_dir / "test.jsonl", test)

    return {
        "module": "B (Material Subject Classification)",
        "dataset": "cais/mmlu (7 STEM/CS subsets) + ccdv/arxiv-classification (streamed sample)",
        "source_url": "https://huggingface.co/datasets/cais/mmlu ; https://huggingface.co/datasets/ccdv/arxiv-classification",
        "license": "cais/mmlu: MIT; ccdv/arxiv-classification: Open arXiv research data",
        "raw_counts": {"mmlu_rows": raw_mmlu, "arxiv_streamed_scanned": raw_arxiv_scanned},
        "processed_counts": {"train": len(train), "validation": len(val), "test": len(test)},
        "leakage_key": "SHA-256 text deduplication + group_id GroupShuffleSplit",
        "output_dir": str(out_dir),
    }


def prepare_module_c_duplicates(paws_limit: int = 8000) -> dict[str, Any]:
    """Module C: Semantic duplicate & paraphrase detection (STS-B + PAWS Wiki)."""
    out_dir = PROCESSED_ROOT / "module_c_duplicates"
    out_dir.mkdir(parents=True, exist_ok=True)

    stsb = load_dataset("sentence-transformers/stsb")
    paws = load_dataset("google-research-datasets/paws", "labeled_final")

    all_pairs: list[dict[str, Any]] = []
    raw_counts = {
        "stsb_total": sum(len(stsb[s]) for s in stsb.keys()),
        "paws_total": sum(len(paws[s]) for s in paws.keys()),
    }

    for sp in stsb.keys():
        for i, item in enumerate(stsb[sp]):
            s1, s2 = str(item["sentence1"]).strip(), str(item["sentence2"]).strip()
            if not s1 or not s2:
                continue
            all_pairs.append({
                "id": f"stsb_{sp}_{i}",
                "sentence1": s1,
                "sentence2": s2,
                "score": float(item["score"]),
                "binary_label": 1 if float(item["score"]) >= 0.7 else 0,
                "source": "sentence-transformers/stsb",
            })

    paws_pool: list[dict[str, Any]] = []
    for sp in paws.keys():
        for i, item in enumerate(paws[sp]):
            s1, s2 = str(item["sentence1"]).strip(), str(item["sentence2"]).strip()
            if not s1 or not s2:
                continue
            paws_pool.append({
                "id": f"paws_{sp}_{i}",
                "sentence1": s1,
                "sentence2": s2,
                "score": float(item["label"]),
                "binary_label": int(item["label"]),
                "source": "google-research-datasets/paws",
            })
    random.Random(SEED).shuffle(paws_pool)
    all_pairs.extend(paws_pool[:paws_limit])

    # Union-Find clustering so any shared sentence stays in the exact same split (zero graph leakage)
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_pair_hashes: set[str] = set()
    dedup_pairs: list[dict[str, Any]] = []
    for row in all_pairs:
        h1, h2 = text_hash(row["sentence1"]), text_hash(row["sentence2"])
        pair_key = "|".join(sorted([h1, h2]))
        if pair_key in seen_pair_hashes:
            continue
        seen_pair_hashes.add(pair_key)
        parent.setdefault(h1, h1)
        parent.setdefault(h2, h2)
        union(h1, h2)
        row["h1"] = h1
        row["h2"] = h2
        row["pair_hash"] = pair_key
        dedup_pairs.append(row)

    for row in dedup_pairs:
        row["cluster_id"] = find(row["h1"])

    train, val, test = group_split_3way(dedup_pairs, group_key="cluster_id", val_ratio=0.15, test_ratio=0.15)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "validation.jsonl", val)
    write_jsonl(out_dir / "test.jsonl", test)

    return {
        "module": "C (Duplicate Detection)",
        "dataset": "sentence-transformers/stsb + google-research-datasets/paws (sampled)",
        "source_url": "https://huggingface.co/datasets/sentence-transformers/stsb ; https://huggingface.co/datasets/google-research-datasets/paws",
        "license": "stsb: Apache 2.0; paws: Google Research open terms",
        "raw_counts": raw_counts,
        "processed_counts": {"train": len(train), "validation": len(val), "test": len(test)},
        "leakage_key": "Connected-component sentence cluster_id GroupShuffleSplit + pair_hash dedup",
        "output_dir": str(out_dir),
    }


def prepare_module_dh_scifact() -> dict[str, Any]:
    """Modules D & H: allenai/scifact claim-to-evidence retrieval pairs."""
    out_dir = PROCESSED_ROOT / "module_dh_scifact"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus_ds = load_dataset("allenai/scifact", "corpus", split="train", trust_remote_code=True)
    claims_train = load_dataset("allenai/scifact", "claims", split="train", trust_remote_code=True)
    claims_val = load_dataset("allenai/scifact", "claims", split="validation", trust_remote_code=True)

    corpus_map: dict[int, dict[str, Any]] = {}
    for doc in corpus_ds:
        doc_id = int(doc["doc_id"])
        corpus_map[doc_id] = {
            "doc_id": doc_id,
            "title": str(doc["title"]).strip(),
            "text": " ".join(doc["abstract"]).strip(),
        }

    def extract_pairs(ds_split, split_label: str) -> list[dict[str, Any]]:
        out = []
        for item in ds_split:
            claim = str(item["claim"]).strip()
            ev_ids = item.get("cited_doc_ids") or []
            if not ev_ids:
                continue
            for did in ev_ids:
                did_int = int(did)
                if did_int not in corpus_map:
                    continue
                doc = corpus_map[did_int]
                out.append({
                    "claim_id": int(item["id"]),
                    "query": claim,
                    "doc_id": did_int,
                    "doc_title": doc["title"],
                    "doc_text": doc["text"],
                    "query_hash": text_hash(claim),
                    "split_origin": split_label,
                })
        return out

    train_pool = extract_pairs(claims_train, "train")
    val_pool = extract_pairs(claims_val, "validation")

    # Remove any claim/doc overlap with held-out official validation test set
    val_doc_ids = {r["doc_id"] for r in val_pool}
    val_q_hashes = {r["query_hash"] for r in val_pool}
    filtered_pool = [
        r for r in train_pool if r["doc_id"] not in val_doc_ids and r["query_hash"] not in val_q_hashes
    ]

    # Connected-component grouping over (claim_id, doc_id) so neither claim nor doc leaks between train & val
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for r in filtered_pool:
        ck, dk = f"c_{r['query_hash']}", f"d_{r['doc_id']}"
        parent.setdefault(ck, ck)
        parent.setdefault(dk, dk)
        union(ck, dk)
    for r in filtered_pool:
        r["component_id"] = find(f"c_{r['query_hash']}")

    train_clean, val_clean, _ = group_split_3way(
        filtered_pool, group_key="component_id", val_ratio=0.18, test_ratio=0.001
    )

    write_jsonl(out_dir / "train.jsonl", train_clean)
    write_jsonl(out_dir / "validation.jsonl", val_clean)
    write_jsonl(out_dir / "test.jsonl", val_pool)
    write_jsonl(out_dir / "corpus.jsonl", list(corpus_map.values()))

    return {
        "module": "D & H (Syllabus/Academic Retrieval)",
        "dataset": "allenai/scifact",
        "source_url": "https://huggingface.co/datasets/allenai/scifact",
        "license": "cc-by-nc-2.0 (Non-commercial academic use)",
        "raw_counts": {"corpus": len(corpus_ds), "claims_train": len(claims_train), "claims_val": len(claims_val)},
        "processed_counts": {"train": len(train_clean), "validation": len(val_clean), "test": len(val_pool)},
        "leakage_key": "Connected-component (query_hash, doc_id) disjointness across train, validation, and test",
        "output_dir": str(out_dir),
    }


def prepare_module_fh_qa(sciq_train_cap: int = 6000, squad_cap: int = 8000) -> dict[str, Any]:
    """Modules F & H: allenai/sciq (MCQ) + rajpurkar/squad_v2 (QA + unanswerable abstention)."""
    out_dir = PROCESSED_ROOT / "module_fh_qa"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. SciQ (context-grounded MCQs)
    sciq = load_dataset("allenai/sciq")
    sciq_rows: list[dict[str, Any]] = []
    for sp in ("train", "validation", "test"):
        for i, item in enumerate(sciq[sp]):
            supp = str(item.get("support", "")).strip()
            if len(supp) < 30:
                continue
            sciq_rows.append({
                "id": f"sciq_{sp}_{i}",
                "context": supp,
                "context_hash": text_hash(supp),
                "question": str(item["question"]).strip(),
                "correct_answer": str(item["correct_answer"]).strip(),
                "distractors": [
                    str(item["distractor1"]).strip(),
                    str(item["distractor2"]).strip(),
                    str(item["distractor3"]).strip(),
                ],
                "source": "allenai/sciq",
            })

    sciq_tr, sciq_va, sciq_te = group_split_3way(sciq_rows, group_key="context_hash", val_ratio=0.12, test_ratio=0.12)
    sciq_tr = sciq_tr[:sciq_train_cap]
    write_jsonl(out_dir / "sciq_train.jsonl", sciq_tr)
    write_jsonl(out_dir / "sciq_validation.jsonl", sciq_va)
    write_jsonl(out_dir / "sciq_test.jsonl", sciq_te)

    # 2. SQuAD v2 (answerable + unanswerable, grouped strictly by Wikipedia title)
    squad = load_dataset("rajpurkar/squad_v2")
    squad_pool: list[dict[str, Any]] = []
    for sp in ("train", "validation"):
        for item in squad[sp]:
            ans_texts = item["answers"]["text"]
            is_answerable = len(ans_texts) > 0
            squad_pool.append({
                "id": str(item["id"]),
                "title": str(item["title"]).strip(),
                "context": str(item["context"]).strip(),
                "context_hash": text_hash(item["context"]),
                "question": str(item["question"]).strip(),
                "answerable": is_answerable,
                "answer": ans_texts[0] if is_answerable else "",
                "source": "rajpurkar/squad_v2",
            })

    # Sample by title so full title clusters stay intact and ratio ~65% ans / ~35% unans is kept
    titles = sorted({r["title"] for r in squad_pool})
    random.Random(SEED).shuffle(titles)
    kept_titles: set[str] = set()
    kept_rows: list[dict[str, Any]] = []
    by_title: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in squad_pool:
        by_title[r["title"]].append(r)
    for t in titles:
        kept_titles.add(t)
        kept_rows.extend(by_title[t])
        if len(kept_rows) >= squad_cap:
            break

    sq_tr, sq_va, sq_te = group_split_3way(kept_rows, group_key="title", val_ratio=0.15, test_ratio=0.15)
    write_jsonl(out_dir / "squadv2_train.jsonl", sq_tr)
    write_jsonl(out_dir / "squadv2_validation.jsonl", sq_va)
    write_jsonl(out_dir / "squadv2_test.jsonl", sq_te)

    return {
        "module": "F & H (Quiz Gen & Grounded RAG QA)",
        "dataset": "allenai/sciq + rajpurkar/squad_v2 (title-grouped sample)",
        "source_url": "https://huggingface.co/datasets/allenai/sciq ; https://huggingface.co/datasets/rajpurkar/squad_v2",
        "license": "sciq: cc-by-nc-3.0; squad_v2: cc-by-sa-4.0",
        "raw_counts": {
            "sciq_total": sum(len(sciq[s]) for s in sciq.keys()),
            "squad_v2_total": sum(len(squad[s]) for s in squad.keys()),
        },
        "processed_counts": {
            "sciq_train": len(sciq_tr),
            "sciq_validation": len(sciq_va),
            "sciq_test": len(sciq_te),
            "squadv2_train": len(sq_tr),
            "squadv2_validation": len(sq_va),
            "squadv2_test": len(sq_te),
        },
        "leakage_key": "sciq: context_hash GroupShuffleSplit; squad_v2: Wikipedia title GroupShuffleSplit",
        "output_dir": str(out_dir),
    }


def prepare_module_e_synthetic_planner(num_students: int = 250, topics_per_student: int = 20) -> dict[str, Any]:
    """Module E: Clearly labeled synthetic student-topic priority dataset (5,000 rows)."""
    out_dir = PROCESSED_ROOT / "module_e_planner_synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    rows: list[dict[str, Any]] = []
    for s_idx in range(num_students):
        sid = f"sim_student_{s_idx:04d}"
        daily_hours = float(np.round(rng.uniform(1.0, 6.0), 1))
        pending_count = int(rng.integers(4, 25))
        for t_idx in range(topics_per_student):
            days_to_exam = int(rng.integers(1, 60))
            mat_cov = float(np.round(rng.choice([0.0, 40.0, 75.0, 100.0], p=[0.1, 0.2, 0.25, 0.45]), 1))
            study_comp = float(np.round(rng.uniform(0.0, 100.0), 1))
            assessed = bool(rng.random() > 0.2)
            mastery = float(np.round(rng.uniform(0.15, 0.95), 3)) if assessed else -1.0  # -1 = not_assessed
            eff_mastery = mastery if assessed else 0.45  # prior for priority calculation
            attempts = int(rng.integers(1, 12)) if assessed else 0
            days_since = int(rng.integers(0, 21))
            difficulty = int(rng.integers(1, 6))
            unit_weight = float(np.round(rng.uniform(0.5, 1.5), 2))
            prereq_mastery = float(np.round(rng.uniform(0.2, 0.95), 3))

            # Calibrated priority formula + realistic noise (target in [0, 1])
            urgency = np.exp(-days_to_exam / 14.0)
            mastery_gap = 1.0 - eff_mastery
            forgetting = min(1.0, days_since / 14.0)
            coverage_ready = 1.0 if mat_cov >= 40.0 else 0.35
            raw_score = (
                0.35 * urgency
                + 0.30 * mastery_gap
                + 0.15 * forgetting
                + 0.10 * (difficulty / 5.0)
                + 0.10 * (1.0 - prereq_mastery)
            ) * unit_weight * coverage_ready
            noisy_score = float(np.clip(raw_score + rng.normal(0.0, 0.03), 0.0, 1.0))

            rows.append({
                "student_id": sid,
                "topic_id": f"{sid}_t{t_idx:02d}",
                "days_to_exam": days_to_exam,
                "material_coverage_pct": mat_cov,
                "study_completion_pct": study_comp,
                "mastery_assessed": int(assessed),
                "current_mastery_score": mastery,
                "quiz_attempt_count": attempts,
                "days_since_last_studied": days_since,
                "estimated_topic_difficulty": difficulty,
                "syllabus_unit_weight": unit_weight,
                "prereq_mastery_avg": prereq_mastery,
                "daily_study_hours_available": daily_hours,
                "pending_topics_count": pending_count,
                "priority_score": round(noisy_score, 4),
                "is_synthetic": True,
            })

    train, val, test = group_split_3way(rows, group_key="student_id", val_ratio=0.15, test_ratio=0.15)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "validation.jsonl", val)
    write_jsonl(out_dir / "test.jsonl", test)

    return {
        "module": "E (Study Planner Priority)",
        "dataset": "StudyMate Synthetic Academic Schedule Simulator (evaluated separately from real scenarios)",
        "source_url": "Generated locally by prepare_public_datasets.py",
        "license": "Project internal synthetic dataset",
        "raw_counts": {"generated_rows": len(rows)},
        "processed_counts": {"train": len(train), "validation": len(val), "test": len(test)},
        "leakage_key": "student_id GroupShuffleSplit",
        "output_dir": str(out_dir),
    }


def prepare_module_g_oulad(max_students: int = 6000) -> dict[str, Any]:
    """Module G: Open University Learning Analytics Dataset (OULAD, UCI 349, CC BY 4.0)."""
    raw_dir = RAW_ROOT / "oulad"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir = PROCESSED_ROOT / "module_g_oulad"
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / "oulad.zip"
    if not zip_path.exists():
        urls = [
            "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip",
            "https://analyse.kmi.open.ac.uk/open_dataset/download",
        ]
        downloaded = False
        for url in urls:
            try:
                resp = requests.get(url, timeout=120)
                if resp.status_code == 200 and len(resp.content) > 1_000_000:
                    zip_path.write_bytes(resp.content)
                    downloaded = True
                    break
            except Exception:
                continue
        if not downloaded:
            raise RuntimeError("Failed to download OULAD dataset from UCI or Open University KMi.")

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in ("assessments.csv", "studentAssessment.csv", "studentInfo.csv", "courses.csv"):
            target = raw_dir / member
            if not target.exists():
                # Handle nested folder inside UCI zip if present
                match = [n for n in zf.namelist() if n.endswith(member)]
                if not match:
                    raise FileNotFoundError(f"{member} missing in OULAD archive")
                target.write_bytes(zf.read(match[0]))

    assessments = pd.read_csv(raw_dir / "assessments.csv")
    stud_assess = pd.read_csv(raw_dir / "studentAssessment.csv")
    stud_info = pd.read_csv(raw_dir / "studentInfo.csv")

    merged = stud_assess.merge(assessments, on="id_assessment", how="inner")
    merged = merged.merge(
        stud_info[["code_module", "code_presentation", "id_student", "studied_credits", "num_of_prev_attempts"]],
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    ).drop_duplicates(subset=["id_student", "id_assessment"])

    merged["score"] = pd.to_numeric(merged["score"], errors="coerce")
    merged = merged.dropna(subset=["score"]).copy()
    merged["date_submitted"] = pd.to_numeric(merged["date_submitted"], errors="coerce").fillna(0)
    merged = merged.sort_values(["id_student", "code_module", "code_presentation", "date_submitted", "id_assessment"])

    # Keep representative subset of students for CPU efficiency while preserving full student sequences
    unique_students = merged["id_student"].unique().tolist()
    random.Random(SEED).shuffle(unique_students)
    kept_students = set(unique_students[:max_students])
    sub = merged[merged["id_student"].isin(kept_students)].copy()

    # Build strictly causal sequential features per (student, course)
    records: list[dict[str, Any]] = []
    for (sid, mod, pres), grp in sub.groupby(["id_student", "code_module", "code_presentation"], sort=False):
        past_scores: list[float] = []
        last_day: float | None = None
        for step_idx, row in enumerate(grp.itertuples(index=False)):
            cur_score = float(row.score) / 100.0
            cur_day = float(row.date_submitted)
            prior_mean = float(np.mean(past_scores)) if past_scores else 0.5
            prior_last = float(past_scores[-1]) if past_scores else 0.5
            days_gap = max(0.0, cur_day - last_day) if last_day is not None else 0.0
            records.append({
                "id_student": int(sid),
                "code_module": str(mod),
                "code_presentation": str(pres),
                "assessment_type": str(row.assessment_type),
                "weight": float(row.weight) if pd.notna(row.weight) else 0.0,
                "step_idx": step_idx,
                "prior_attempts": len(past_scores),
                "prior_mean_score": round(prior_mean, 4),
                "prior_last_score": round(prior_last, 4),
                "days_since_last_assessment": days_gap,
                "num_of_prev_attempts": int(row.num_of_prev_attempts) if pd.notna(row.num_of_prev_attempts) else 0,
                "target_score": round(cur_score, 4),
                "target_pass": int(cur_score >= 0.5),  # >=50% mastery threshold
            })
            past_scores.append(cur_score)
            last_day = cur_day

    # Hold out course 'GGG' completely as unseen-topic test set, and split remaining students into train/val
    unseen_course = [r for r in records if r["code_module"] == "GGG"]
    seen_courses = [r for r in records if r["code_module"] != "GGG"]
    unseen_students = {r["id_student"] for r in unseen_course}
    seen_courses = [r for r in seen_courses if r["id_student"] not in unseen_students]

    tr, va, te_seen = group_split_3way(seen_courses, group_key="id_student", val_ratio=0.15, test_ratio=0.15)
    write_jsonl(out_dir / "train.jsonl", tr)
    write_jsonl(out_dir / "validation.jsonl", va)
    write_jsonl(out_dir / "test_seen_courses.jsonl", te_seen)
    write_jsonl(out_dir / "test_unseen_course_GGG.jsonl", unseen_course)

    return {
        "module": "G (Progress Tracking / Mastery)",
        "dataset": "OULAD (Open University Learning Analytics Dataset, UCI ID 349)",
        "source_url": "https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset",
        "license": "CC BY 4.0",
        "raw_counts": {"merged_assessments": len(merged), "sampled_students": len(kept_students)},
        "processed_counts": {
            "train": len(tr),
            "validation": len(va),
            "test_seen_courses": len(te_seen),
            "test_unseen_course_GGG": len(unseen_course),
        },
        "leakage_key": "Causal step ordering + id_student GroupShuffleSplit + held-out course GGG",
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare StudyMate Phase 2 datasets on D:\\")
    parser.add_argument("--modules", nargs="+", default=["A", "B", "C", "DH", "E", "FH", "G"])
    args = parser.parse_args()

    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)

    manifest_path = PROCESSED_ROOT / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["generated_at"] = datetime.now(timezone.utc).isoformat()
    else:
        manifest = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "datasets": {},
        }

    runners = {
        "A": prepare_module_a_iam,
        "B": prepare_module_b_classifier,
        "C": prepare_module_c_duplicates,
        "DH": prepare_module_dh_scifact,
        "E": prepare_module_e_synthetic_planner,
        "FH": prepare_module_fh_qa,
        "G": prepare_module_g_oulad,
    }

    for mod in args.modules:
        print(f"=== Preparing Module {mod} ===")
        info = runners[mod]()
        manifest["datasets"][mod] = info
        print(json.dumps(info, indent=2))

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
