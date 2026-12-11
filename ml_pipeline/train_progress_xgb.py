"""Module G: Progress Tracking & Mastery — Logistic Baseline vs. Topic-Agnostic XGBoost (+ Unseen Course Eval)."""

from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)

# Strictly topic-agnostic causal features (no hardcoded topic/module IDs)
FEATURES = [
    "weight",
    "step_idx",
    "prior_attempts",
    "prior_mean_score",
    "prior_last_score",
    "days_since_last_assessment",
    "num_of_prev_attempts",
]


def eval_split(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    preds = (probs >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, probs)), 4),
    }


def to_xy(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[float(r[f]) for f in FEATURES] for r in rows], dtype=np.float32)
    y = np.array([int(r["target_pass"]) for r in rows], dtype=np.int32)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    args = parser.parse_args()

    setup_runtime()
    data_dir = PROCESSED_ROOT / "module_g_oulad"
    train_rows = read_jsonl(data_dir / "train.jsonl", limit=2500 if args.mode == "pilot" else None)
    val_rows = read_jsonl(data_dir / "validation.jsonl")
    seen_test_rows = read_jsonl(data_dir / "test_seen_courses.jsonl")
    unseen_rows = read_jsonl(data_dir / "test_unseen_course_GGG.jsonl")

    X_tr, y_tr = to_xy(train_rows)
    X_va, y_va = to_xy(val_rows)
    X_seen, y_seen = to_xy(seen_test_rows)
    X_unseen, y_unseen = to_xy(unseen_rows)

    # Baseline: Standardized Logistic Regression
    scaler = StandardScaler()
    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(scaler.fit_transform(X_tr), y_tr)
    base_val = eval_split(y_va, lr.predict_proba(scaler.transform(X_va))[:, 1])
    base_unseen = eval_split(y_unseen, lr.predict_proba(scaler.transform(X_unseen))[:, 1])

    # XGBoost Classifier
    n_est = 60 if args.mode == "pilot" else 200
    model = xgb.XGBClassifier(
        n_estimators=n_est,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=8,
        eval_metric="logloss",
    )

    with MemoryTimer() as timer:
        model.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
        timer.sample()

    evals = model.evals_result()
    history = [
        {"step": i + 1, "train_loss": round(float(tr), 5), "val_loss": round(float(va), 5)}
        for i, (tr, va) in enumerate(zip(evals["validation_0"]["logloss"], evals["validation_1"]["logloss"]))
    ]

    p_va = model.predict_proba(X_va)[:, 1]
    p_seen = model.predict_proba(X_seen)[:, 1]
    p_unseen = model.predict_proba(X_unseen)[:, 1]

    # Cold-start vs Repeat-attempt breakdown on validation
    cold_mask = np.array([r["prior_attempts"] == 0 for r in val_rows])
    warm_mask = ~cold_mask

    ckpt_dir = CHECKPOINTS_ROOT / f"module_g_progress_{args.mode}_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "xgb_progress.json"
    model.get_booster().save_model(ckpt_path)

    booster = xgb.Booster()
    booster.load_model(ckpt_path)
    smoke_probs = booster.predict(xgb.DMatrix(X_va[:5]))
    assert np.allclose(smoke_probs, model.predict_proba(X_va[:5])[:, 1], atol=1e-5)

    report = {
        "module": "G",
        "model": "Stage-1 Topic-Agnostic XGBoost Classifier (OULAD)",
        "mode": args.mode,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "baseline_logreg_val": base_val,
        "baseline_logreg_unseen_GGG": base_unseen,
        "trained_xgb_val": eval_split(y_va, p_va),
        "trained_xgb_test_seen": eval_split(y_seen, p_seen),
        "trained_xgb_test_unseen_GGG": eval_split(y_unseen, p_unseen),
        "val_cold_start_prior0": eval_split(y_va[cold_mask], p_va[cold_mask]),
        "val_warm_prior_ge1": eval_split(y_va[warm_mask], p_va[warm_mask]),
        "checkpoint_path": str(ckpt_path),
    }
    paths = save_training_artifacts(f"module_g_progress_{args.mode}", history, report)
    report["artifacts"] = paths
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
