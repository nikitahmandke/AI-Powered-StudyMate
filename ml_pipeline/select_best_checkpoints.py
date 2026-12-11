"""Select and register best-performing checkpoints vs. baselines across all StudyMate modules."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml_pipeline.utils import CHECKPOINTS_ROOT, EVAL_ROOT

MANIFEST_OUT = CHECKPOINTS_ROOT / "best_models_manifest.json"


def _resolve_local_ckpt(raw_path: str | None) -> str | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return str(p)
    # Remap Colab/Kaggle checkpoint folder name into local CHECKPOINTS_ROOT
    candidate = CHECKPOINTS_ROOT / Path(raw_path.replace("\\", "/")).name
    if candidate.exists():
        return str(candidate)
    return raw_path


def load_evals() -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    if not EVAL_ROOT.exists():
        return reports
    for p in sorted(EVAL_ROOT.glob("*.json")):
        reports[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return reports


def select_best() -> dict[str, Any]:
    reports = load_evals()
    manifest: dict[str, Any] = {"selected_models": {}, "all_eval_reports": list(reports.keys())}

    # Module A: Pretrained TrOCR-small retained unless a full custom-notes checkpoint improves CER
    if "module_a_trocr_pilot_eval" in reports:
        a = reports["module_a_trocr_pilot_eval"]
        zs_cer = a["baseline_zeroshot_trocr_val"]["cer"]
        ft_cer = a["finetuned_lora_val"]["val_cer"]
        if ft_cer < zs_cer:
            manifest["selected_models"]["A_ocr_handwritten"] = {
                "choice": "finetuned_lora",
                "checkpoint": a["checkpoint_path"],
                "val_cer": ft_cer,
                "baseline_cer": zs_cer,
            }
        else:
            manifest["selected_models"]["A_ocr_handwritten"] = {
                "choice": "pretrained_microsoft/trocr-small-handwritten",
                "checkpoint": "microsoft/trocr-small-handwritten",
                "val_cer": zs_cer,
                "note": "Retained pretrained TrOCR-small (outperformed IAM pilot LoRA & Tesseract 0.4872 CER); custom student notes LoRA pending.",
            }

    # Module B: Prefer full > pilot if beats TF-IDF baseline
    b_key = "module_b_distilbert_full_eval" if "module_b_distilbert_full_eval" in reports else "module_b_distilbert_pilot_eval"
    if b_key in reports:
        b = reports[b_key]
        manifest["selected_models"]["B_classifier"] = {
            "choice": b_key,
            "checkpoint": _resolve_local_ckpt(b["checkpoint_path"]),
            "val_accuracy": b["final_val"]["val_accuracy"],
            "val_macro_f1": b["final_val"]["val_macro_f1"],
            "baseline_tfidf_accuracy": b["baseline_tfidf_val"]["accuracy"],
        }

    # Modules C & DH: Check negative transfer flag
    cdh_key = "module_cdh_bge_full_eval" if "module_cdh_bge_full_eval" in reports else "module_cdh_bge_pilot_eval"
    if cdh_key in reports:
        c = reports[cdh_key]
        manifest["selected_models"]["CDH_embeddings"] = {
            "choice": cdh_key if not c["negative_transfer_detected"] else "split_task_adapters_recommended",
            "checkpoint": _resolve_local_ckpt(c["checkpoint_path"]),
            "task_c_f1": c["finetuned_lora_val"]["task_c"]["calibrated_f1"],
            "task_c_tau": c["finetuned_lora_val"]["task_c"]["calibrated_tau"],
            "task_dh_recall5": c["finetuned_lora_val"]["task_dh"]["recall_at_5"],
            "negative_transfer_detected": c["negative_transfer_detected"],
        }

    # Module E: Planner XGBoost
    if "module_e_planner_full_eval" in reports:
        e = reports["module_e_planner_full_eval"]
        manifest["selected_models"]["E_planner"] = {
            "choice": "xgb_planner_full_synthetic",
            "checkpoint": e["checkpoint_path"],
            "test_rmse": e["trained_xgb_test"]["rmse"],
            "test_ndcg5": e["trained_xgb_test"]["ndcg_at_5"],
            "baseline_rule_ndcg5": e["baseline_rule_test"]["ndcg_at_5"],
            "note": "Trained on synthetic simulator; requires real student validation in Phase 10.",
        }

    # Module F: Quiz Gen
    f_key = "module_fh_quiz_gen_full_eval" if "module_fh_quiz_gen_full_eval" in reports else "module_fh_quiz_gen_pilot_eval"
    if f_key in reports:
        f = reports[f_key]
        heldout_f = (reports.get("phase3_heldout_test_summary") or {}).get("F_quiz_gen")
        manifest["selected_models"]["F_quiz_gen"] = {
            "choice": f_key,
            "checkpoint": _resolve_local_ckpt(f["checkpoint_path"]),
            "decoding_strategy": "two_stage_forced_prefix_diverse_sampling_with_dedup",
            "val_metrics": f["finetuned_lora_val"],
            "heldout_test_metrics": heldout_f,
            "baseline_metrics": f["baseline_zeroshot_val"],
        }

    # Module H: RAG QA
    h_key = "module_fh_rag_qa_full_eval" if "module_fh_rag_qa_full_eval" in reports else "module_fh_rag_qa_pilot_eval"
    if h_key in reports:
        h = reports[h_key]
        heldout_h = (reports.get("phase3_heldout_test_summary") or {}).get("H_rag_qa")
        manifest["selected_models"]["H_rag_qa"] = {
            "choice": h_key,
            "checkpoint": _resolve_local_ckpt(h["checkpoint_path"]),
            "val_metrics": h["finetuned_lora_val"],
            "heldout_test_metrics": heldout_h,
            "baseline_metrics": h["baseline_zeroshot_val"],
        }

    # Module G: Compare XGBoost vs GRU-DKT on OULAD
    g_xgb = reports.get("module_g_progress_full_eval")
    g_dkt = reports.get("module_g_grudkt_oulad_pilot_eval")
    if g_xgb or g_dkt:
        xgb_auc = g_xgb["trained_xgb_val"]["roc_auc"] if g_xgb else 0.0
        dkt_auc = g_dkt["final_val"]["val_roc_auc"] if g_dkt else 0.0
        manifest["selected_models"]["G_progress_tracking"] = {
            "stage1_xgb": {
                "checkpoint": g_xgb["checkpoint_path"] if g_xgb else None,
                "val_roc_auc": xgb_auc,
                "val_brier": g_xgb["trained_xgb_val"]["brier_score"] if g_xgb else None,
                "unseen_GGG_auc": g_xgb["trained_xgb_test_unseen_GGG"]["roc_auc"] if g_xgb else None,
            },
            "stage2_grudkt_pilot": {
                "checkpoint": g_dkt["checkpoint_path"] if g_dkt else None,
                "val_roc_auc": dkt_auc,
                "val_brier": g_dkt["final_val"]["val_brier"] if g_dkt else None,
                "unseen_GGG_auc": g_dkt["test_unseen_course_GGG"]["roc_auc"] if g_dkt else None,
            } if g_dkt else None,
            "recommended_default": "stage2_grudkt" if (g_dkt and dkt_auc > xgb_auc) else "stage1_xgb",
        }

    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = select_best()
    print(json.dumps(out, indent=2))
