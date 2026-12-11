"""Module E: Study Planner Priority — Rule-Based Baseline vs. XGBoost Regressor."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, ndcg_score
import xgboost as xgb

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)

FEATURES = [
    "days_to_exam",
    "material_coverage_pct",
    "study_completion_pct",
    "mastery_assessed",
    "current_mastery_score",
    "quiz_attempt_count",
    "days_since_last_studied",
    "estimated_topic_difficulty",
    "syllabus_unit_weight",
    "prereq_mastery_avg",
    "daily_study_hours_available",
    "pending_topics_count",
]


def rule_based_priority(rows: list[dict]) -> np.ndarray:
    """Deterministic Earliest-Deadline-First + coverage heuristic baseline."""
    preds = []
    for r in rows:
        urgency = 1.0 / max(1.0, float(r["days_to_exam"]))
        cov_factor = 1.0 if r["material_coverage_pct"] >= 40.0 else 0.35
        eff_mastery = r["current_mastery_score"] if r["mastery_assessed"] else 0.5
        score = (0.6 * urgency * 7.0 + 0.4 * (1.0 - eff_mastery)) * cov_factor
        preds.append(float(np.clip(score, 0.0, 1.0)))
    return np.array(preds, dtype=np.float32)


def group_ndcg_at_5(rows: list[dict], preds: np.ndarray) -> float:
    by_student: dict[str, list[tuple[float, float]]] = {}
    for r, p in zip(rows, preds):
        by_student.setdefault(r["student_id"], []).append((float(r["priority_score"]), float(p)))
    scores = []
    for pairs in by_student.values():
        if len(pairs) < 2:
            continue
        y_true = np.array([[x[0] for x in pairs]])
        y_pred = np.array([[x[1] for x in pairs]])
        scores.append(float(ndcg_score(y_true, y_pred, k=5)))
    return round(float(np.mean(scores)) if scores else 0.0, 4)


def evaluate_preds(rows: list[dict], preds: np.ndarray) -> dict[str, float]:
    y = np.array([float(r["priority_score"]) for r in rows])
    rmse = float(np.sqrt(mean_squared_error(y, preds)))
    mae = float(mean_absolute_error(y, preds))
    rho = float(spearmanr(y, preds).statistic)
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "spearman_rho": round(rho, 4),
        "ndcg_at_5": group_ndcg_at_5(rows, preds),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    args = parser.parse_args()

    setup_runtime()
    data_dir = PROCESSED_ROOT / "module_e_planner_synthetic"
    train_rows = read_jsonl(data_dir / "train.jsonl", limit=500 if args.mode == "pilot" else None)
    val_rows = read_jsonl(data_dir / "validation.jsonl")
    test_rows = read_jsonl(data_dir / "test.jsonl")

    X_train = np.array([[float(r[f]) for f in FEATURES] for r in train_rows], dtype=np.float32)
    y_train = np.array([float(r["priority_score"]) for r in train_rows], dtype=np.float32)
    X_val = np.array([[float(r[f]) for f in FEATURES] for r in val_rows], dtype=np.float32)
    y_val = np.array([float(r["priority_score"]) for r in val_rows], dtype=np.float32)
    X_test = np.array([[float(r[f]) for f in FEATURES] for r in test_rows], dtype=np.float32)

    baseline_val = evaluate_preds(val_rows, rule_based_priority(val_rows))
    baseline_test = evaluate_preds(test_rows, rule_based_priority(test_rows))

    n_est = 60 if args.mode == "pilot" else 200
    model = xgb.XGBRegressor(
        n_estimators=n_est,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=8,
        eval_metric="rmse",
    )

    with MemoryTimer() as timer:
        model.fit(X_train, y_train, eval_set=[(X_train, y_train), (X_val, y_val)], verbose=False)
        timer.sample()

    evals = model.evals_result()
    tr_rmse = evals["validation_0"]["rmse"]
    va_rmse = evals["validation_1"]["rmse"]
    history = [
        {"step": i + 1, "train_loss": round(float(tr), 5), "val_loss": round(float(va), 5)}
        for i, (tr, va) in enumerate(zip(tr_rmse, va_rmse))
    ]

    val_preds = np.clip(model.predict(X_val), 0.0, 1.0)
    test_preds = np.clip(model.predict(X_test), 0.0, 1.0)

    ckpt_dir = CHECKPOINTS_ROOT / f"module_e_planner_{args.mode}_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "xgb_planner.json"
    model.get_booster().save_model(ckpt_path)

    # Inference smoke test via Booster
    booster = xgb.Booster()
    booster.load_model(ckpt_path)
    smoke_preds = booster.predict(xgb.DMatrix(X_val[:5]))
    assert np.allclose(smoke_preds, model.predict(X_val[:5]), atol=1e-5)

    report = {
        "module": "E",
        "model": "XGBoost Regressor (Synthetic Schedule Simulator — requires real-user pilot validation in Phase 10)",
        "mode": args.mode,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "test_samples": len(test_rows),
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "baseline_rule_val": baseline_val,
        "baseline_rule_test": baseline_test,
        "trained_xgb_val": evaluate_preds(val_rows, val_preds),
        "trained_xgb_test": evaluate_preds(test_rows, test_preds),
        "checkpoint_path": str(ckpt_path),
    }
    paths = save_training_artifacts(f"module_e_planner_{args.mode}", history, report)
    report["artifacts"] = paths
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
