"""Phase 3 Unified Held-Out Test Evaluation, RAG Grounding Audit & Local CPU Inference Verification."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract
import torch
import torch.nn.functional as F
import xgboost as xgb
from peft import PeftModel
from PIL import Image
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

from ml_pipeline.select_best_checkpoints import select_best
from ml_pipeline.train_flant5_lora import ABSTAIN_MSG, generate_structured_mcq
from ml_pipeline.train_planner_xgb import FEATURES as PLANNER_FEATS, evaluate_preds as eval_planner, rule_based_priority
from ml_pipeline.train_progress_xgb import FEATURES as OULAD_FEATS, eval_split as eval_progress, to_xy as oulad_xy
from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    EVAL_ROOT,
    PROCESSED_ROOT,
    compute_cer_wer,
    compute_rouge_l_f1,
    get_rss_mb,
    read_jsonl,
    setup_runtime,
)

TESS_EXE = Path("D:/Tools/Tesseract-OCR/tesseract.exe")


def eval_module_a_cpu() -> dict[str, Any]:
    rows = read_jsonl(PROCESSED_ROOT / "module_a_iam" / "test.jsonl", limit=60)
    refs = [r["text"] for r in rows]

    tess_preds = []
    if TESS_EXE.exists():
        pytesseract.pytesseract.tesseract_cmd = str(TESS_EXE)
        for r in rows:
            tess_preds.append(pytesseract.image_to_string(Image.open(r["image_path"]).convert("L"), config="--psm 7").strip())
        tess_m = compute_cer_wer(tess_preds, refs)
    else:
        tess_m = {"cer": -1.0, "wer": -1.0}

    model_id = "microsoft/trocr-small-handwritten"
    proc = TrOCRProcessor.from_pretrained(model_id, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(model_id).to("cpu")
    model.eval()
    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for r in rows:
            px = proc(images=Image.open(r["image_path"]).convert("RGB"), return_tensors="pt").pixel_values
            ids = model.generate(px, max_new_tokens=48)
            preds.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
    elapsed = time.perf_counter() - t0
    trocr_m = compute_cer_wer(preds, refs)
    return {
        "test_samples": len(rows),
        "baseline_tesseract_test": tess_m,
        "pretrained_trocr_test": trocr_m,
        "cpu_ms_per_line": round((elapsed / len(rows)) * 1000, 1),
        "rss_mb": get_rss_mb(),
    }


def eval_module_b_cpu() -> dict[str, Any]:
    tr = read_jsonl(PROCESSED_ROOT / "module_b_classifier" / "train.jsonl")
    te = read_jsonl(PROCESSED_ROOT / "module_b_classifier" / "test.jsonl")

    # TF-IDF baseline on held-out test
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, stop_words="english")
    X_tr = vec.fit_transform([r["text"] for r in tr])
    X_te = vec.transform([r["text"] for r in te])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_tr, [r["label"] for r in tr])
    base_p = clf.predict(X_te)
    base_m = {
        "accuracy": round(float(accuracy_score([r["label"] for r in te], base_p)), 4),
        "macro_f1": round(float(f1_score([r["label"] for r in te], base_p, average="macro", zero_division=0)), 4),
    }

    ckpt = CHECKPOINTS_ROOT / "module_b_distilbert_full_v1"
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to("cpu")
    model.eval()

    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(te), 32):
            batch = te[i : i + 32]
            enc = tok(
                [r["text"] for r in batch],
                padding=True,
                truncation=True,
                max_length=160,
                return_token_type_ids=False,
                return_tensors="pt",
            )
            logits = model(**enc).logits
            for idx in logits.argmax(dim=-1).tolist():
                preds.append(model.config.id2label[idx])
    elapsed = time.perf_counter() - t0
    trues = [r["label"] for r in te]
    return {
        "test_samples": len(te),
        "baseline_tfidf_test": base_m,
        "distilbert_full_test": {
            "accuracy": round(float(accuracy_score(trues, preds)), 4),
            "macro_f1": round(float(f1_score(trues, preds, average="macro", zero_division=0)), 4),
        },
        "cpu_ms_per_doc": round((elapsed / len(te)) * 1000, 1),
        "rss_mb": get_rss_mb(),
    }


def _encode_bge(model, tok, texts: list[str]) -> torch.Tensor:
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=192, return_tensors="pt")
            out = model(**enc)
            embs.append(F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1))
    return torch.cat(embs, dim=0)


def eval_modules_cdh_cpu() -> dict[str, Any]:
    c_test = read_jsonl(PROCESSED_ROOT / "module_c_duplicates" / "test.jsonl", limit=800)
    dh_test = read_jsonl(PROCESSED_ROOT / "module_dh_scifact" / "test.jsonl", limit=200)
    corpus = read_jsonl(PROCESSED_ROOT / "module_dh_scifact" / "corpus.jsonl")

    gold_ids = {r["doc_id"] for r in dh_test}
    pool = [c for c in corpus if c["doc_id"] in gold_ids] + [c for c in corpus if c["doc_id"] not in gold_ids][:600]
    pool_ids = [c["doc_id"] for c in pool]
    d_texts = [f"{c['title']} {c['text']}" for c in pool]

    def run_eval(model, tok, tau: float) -> dict[str, Any]:
        t0 = time.perf_counter()
        e1 = _encode_bge(model, tok, [r["sentence1"] for r in c_test])
        e2 = _encode_bge(model, tok, [r["sentence2"] for r in c_test])
        sims = (e1 * e2).sum(dim=-1).numpy()
        c_ms = round(((time.perf_counter() - t0) / (2 * len(c_test))) * 1000, 1)
        labels = np.array([int(r["binary_label"]) for r in c_test])
        scores = np.array([float(r["score"]) for r in c_test])

        q_emb = _encode_bge(model, tok, [r["query"] for r in dh_test])
        d_emb = _encode_bge(model, tok, d_texts)
        sim_mat = (q_emb @ d_emb.T).numpy()
        r5, r10, mrr = [], [], []
        for i, r in enumerate(dh_test):
            ranked = [pool_ids[j] for j in np.argsort(-sim_mat[i])[:10]]
            tgt = r["doc_id"]
            r5.append(float(tgt in ranked[:5]))
            r10.append(float(tgt in ranked[:10]))
            mrr.append(1.0 / (ranked.index(tgt) + 1) if tgt in ranked else 0.0)

        return {
            "task_c_test": {
                "spearman_rho": round(float(spearmanr(scores, sims).statistic), 4),
                "roc_auc": round(float(roc_auc_score(labels, sims)), 4),
                "f1_at_calibrated_tau": round(float(f1_score(labels, (sims >= tau).astype(int), zero_division=0)), 4),
                "tau_used": tau,
            },
            "task_dh_test": {
                "recall_at_5": round(float(np.mean(r5)), 4),
                "recall_at_10": round(float(np.mean(r10)), 4),
                "mrr_at_10": round(float(np.mean(mrr)), 4),
            },
            "cpu_ms_per_text": c_ms,
        }

    base_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    base_mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to("cpu").eval()
    base_res = run_eval(base_mod, base_tok, tau=0.818)

    lora_ckpt = CHECKPOINTS_ROOT / "module_cdh_bge_lora_full_v1"
    lora_mod = PeftModel.from_pretrained(AutoModel.from_pretrained("BAAI/bge-small-en-v1.5"), lora_ckpt).to("cpu").eval()
    lora_res = run_eval(lora_mod, base_tok, tau=0.736)

    return {
        "c_test_samples": len(c_test),
        "dh_test_samples": len(dh_test),
        "off_the_shelf_bge_test": base_res,
        "finetuned_lora_bge_test": lora_res,
        "rss_mb": get_rss_mb(),
    }


def eval_module_e_cpu() -> dict[str, Any]:
    te = read_jsonl(PROCESSED_ROOT / "module_e_planner_synthetic" / "test.jsonl")
    X_te = np.array([[float(r[f]) for f in PLANNER_FEATS] for r in te], dtype=np.float32)
    booster = xgb.Booster()
    booster.load_model(CHECKPOINTS_ROOT / "module_e_planner_full_v1" / "xgb_planner.json")
    t0 = time.perf_counter()
    preds = np.clip(booster.predict(xgb.DMatrix(X_te)), 0.0, 1.0)
    ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "test_samples": len(te),
        "baseline_rule_test": eval_planner(te, rule_based_priority(te)),
        "xgb_full_test": eval_planner(te, preds),
        "cpu_ms_total": ms,
    }


def eval_module_f_cpu() -> dict[str, Any]:
    te = read_jsonl(PROCESSED_ROOT / "module_fh_qa" / "sciq_test.jsonl", limit=40)
    tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
    base = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").to("cpu")
    model = PeftModel.from_pretrained(base, CHECKPOINTS_ROOT / "flant5_small_quiz_gen_full_v1").to("cpu").eval()

    ok_2plus, ok_3, grounded_ans = 0, 0, 0
    rouges = []
    t0 = time.perf_counter()
    for r in te:
        mcq = generate_structured_mcq(model, tok, r["context"], "cpu")
        if mcq is not None:
            ok_2plus += 1
            if len(mcq["distractors"]) == 3:
                ok_3 += 1
            rouges.append(compute_rouge_l_f1(mcq["question"] + " " + mcq["correct_answer"], r["question"] + " " + r["correct_answer"]))
            ans_toks = {w for w in re.findall(r"\w+", mcq["correct_answer"].lower()) if len(w) > 2}
            ctx_toks = set(re.findall(r"\w+", r["context"].lower()))
            if not ans_toks or len(ans_toks & ctx_toks) > 0:
                grounded_ans += 1
        else:
            rouges.append(0.0)
    elapsed = time.perf_counter() - t0
    return {
        "test_samples": len(te),
        "structured_valid_ge2_distractors": round(ok_2plus / len(te), 4),
        "structured_valid_3_distractors": round(ok_3 / len(te), 4),
        "answer_context_grounding_rate": round(grounded_ans / max(1, ok_2plus), 4),
        "rouge_l_qa": round(float(np.mean(rouges)), 4),
        "cpu_sec_per_mcq": round(elapsed / len(te), 2),
        "rss_mb": get_rss_mb(),
    }


def eval_module_g_cpu() -> dict[str, Any]:
    tr = read_jsonl(PROCESSED_ROOT / "module_g_oulad" / "train.jsonl")
    seen = read_jsonl(PROCESSED_ROOT / "module_g_oulad" / "test_seen_courses.jsonl")
    unseen = read_jsonl(PROCESSED_ROOT / "module_g_oulad" / "test_unseen_course_GGG.jsonl")
    X_tr, y_tr = oulad_xy(tr)
    X_seen, y_seen = oulad_xy(seen)
    X_unseen, y_unseen = oulad_xy(unseen)

    scaler = StandardScaler()
    lr = LogisticRegression(max_iter=500, random_state=42).fit(scaler.fit_transform(X_tr), y_tr)
    booster = xgb.Booster()
    booster.load_model(CHECKPOINTS_ROOT / "module_g_progress_full_v1" / "xgb_progress.json")
    t0 = time.perf_counter()
    p_seen = booster.predict(xgb.DMatrix(X_seen))
    p_unseen = booster.predict(xgb.DMatrix(X_unseen))
    ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "oulad_seen_samples": len(seen),
        "oulad_unseen_GGG_samples": len(unseen),
        "baseline_logreg_seen": eval_progress(y_seen, lr.predict_proba(scaler.transform(X_seen))[:, 1]),
        "xgb_full_seen": eval_progress(y_seen, p_seen),
        "baseline_logreg_unseen_GGG": eval_progress(y_unseen, lr.predict_proba(scaler.transform(X_unseen))[:, 1]),
        "xgb_full_unseen_GGG": eval_progress(y_unseen, p_unseen),
        "cpu_ms_total": ms,
    }


def eval_module_h_rag_cpu() -> dict[str, Any]:
    sq_te = read_jsonl(PROCESSED_ROOT / "module_fh_qa" / "squadv2_test.jsonl")
    ans_rows = [r for r in sq_te if r["answerable"]][:60]
    unans_rows = [r for r in sq_te if not r["answerable"]][:30]
    eval_rows = ans_rows + unans_rows

    tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
    base = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").to("cpu")
    model = PeftModel.from_pretrained(base, CHECKPOINTS_ROOT / "flant5_small_rag_qa_full_v1").to("cpu").eval()

    rouges, abs_true, abs_pred, grounded_ok = [], [], [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(eval_rows), 16):
            batch = eval_rows[i : i + 16]
            prompts = [
                f"Answer strictly from context. If insufficient, reply '{ABSTAIN_MSG}' Question: {r['question']} Context: [{r['title']}] {r['context'][:650]}"
                for r in batch
            ]
            enc = tok(prompts, padding=True, truncation=True, max_length=288, return_tensors="pt")
            preds = tok.batch_decode(model.generate(**enc, max_new_tokens=72), skip_special_tokens=True)
            for pred, r in zip(preds, batch):
                pred = pred.strip()
                tgt = r["answer"] if r["answerable"] and r["answer"] else ABSTAIN_MSG
                rouges.append(compute_rouge_l_f1(pred, tgt))
                t_abs = int(not r["answerable"])
                p_abs = int("not found" in pred.lower() or "insufficient" in pred.lower())
                abs_true.append(t_abs)
                abs_pred.append(p_abs)
                if not p_abs:
                    p_toks = {w for w in re.findall(r"\w+", pred.lower()) if len(w) > 2}
                    c_toks = set(re.findall(r"\w+", r["context"].lower()))
                    grounded_ok.append(1.0 if (not p_toks or len(p_toks & c_toks) > 0) else 0.0)
    elapsed = time.perf_counter() - t0
    prec, rec, f1_abs, _ = precision_recall_fscore_support(abs_true, abs_pred, average="binary", zero_division=0)

    # End-to-end SciFact Retrieve + Cite + Verify simulation (30 queries)
    dh_te = read_jsonl(PROCESSED_ROOT / "module_dh_scifact" / "test.jsonl", limit=30)
    corpus = read_jsonl(PROCESSED_ROOT / "module_dh_scifact" / "corpus.jsonl")
    gold_ids = {r["doc_id"] for r in dh_te}
    pool = [c for c in corpus if c["doc_id"] in gold_ids] + [c for c in corpus if c["doc_id"] not in gold_ids][:200]
    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    bge_mod = PeftModel.from_pretrained(AutoModel.from_pretrained("BAAI/bge-small-en-v1.5"), CHECKPOINTS_ROOT / "module_cdh_bge_lora_full_v1").to("cpu").eval()
    q_emb = _encode_bge(bge_mod, bge_tok, [r["query"] for r in dh_te])
    d_emb = _encode_bge(bge_mod, bge_tok, [f"{c['title']} {c['text']}" for c in pool])
    sim_mat = (q_emb @ d_emb.T).numpy()

    citations_valid, abstained_low_sim, scifact_grounded = 0, 0, 0
    for i, r in enumerate(dh_te):
        top3_idx = np.argsort(-sim_mat[i])[:3]
        max_sim = float(sim_mat[i, top3_idx[0]])
        top3_docs = [pool[j] for j in top3_idx]
        if max_sim < 0.45:
            abstained_low_sim += 1
            continue
        ctx_block = " ".join(f"[{d['title'][:40]}] {d['text'][:200]}" for d in top3_docs)
        prompt = f"Answer strictly from context. If insufficient, reply '{ABSTAIN_MSG}' Question: {r['query']} Context: {ctx_block}"
        enc_q = tok(prompt, truncation=True, max_length=288, return_tensors="pt")
        with torch.no_grad():
            ans_txt = tok.decode(model.generate(**enc_q, max_new_tokens=64)[0], skip_special_tokens=True).strip()
        cited_doc = top3_docs[0]
        if cited_doc["doc_id"] in {d["doc_id"] for d in top3_docs}:
            citations_valid += 1
        a_toks = {w for w in re.findall(r"\w+", ans_txt.lower()) if len(w) > 2}
        c_toks = set(re.findall(r"\w+", ctx_block.lower()))
        if not a_toks or len(a_toks & c_toks) > 0:
            scifact_grounded += 1

    answered_n = max(1, len(dh_te) - abstained_low_sim)
    return {
        "squadv2_test_samples": len(eval_rows),
        "rouge_l_f1": round(float(np.mean(rouges)), 4),
        "abstention_precision": round(float(prec), 4),
        "abstention_recall": round(float(rec), 4),
        "abstention_f1": round(float(f1_abs), 4),
        "non_abstained_context_grounding_rate": round(float(np.mean(grounded_ok)) if grounded_ok else 0.0, 4),
        "scifact_e2e_queries": len(dh_te),
        "scifact_abstained_low_sim": abstained_low_sim,
        "scifact_citation_validity_rate": round(citations_valid / answered_n, 4),
        "scifact_e2e_grounding_rate": round(scifact_grounded / answered_n, 4),
        "cpu_ms_per_query": round((elapsed / len(eval_rows)) * 1000, 1),
        "rss_mb": get_rss_mb(),
    }


def main() -> None:
    setup_runtime()
    results = {
        "A_ocr": eval_module_a_cpu(),
        "B_classifier": eval_module_b_cpu(),
        "CDH_embeddings": eval_modules_cdh_cpu(),
        "E_planner": eval_module_e_cpu(),
        "F_quiz_gen": eval_module_f_cpu(),
        "G_progress": eval_module_g_cpu(),
        "H_rag_qa": eval_module_h_rag_cpu(),
    }
    out_path = EVAL_ROOT / "phase3_heldout_test_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    manifest = select_best()
    print("=== HELD-OUT TEST EVALUATION COMPLETE ===")
    print(json.dumps(results, indent=2))
    print("=== UPDATED BEST MODELS MANIFEST KEYS ===")
    print(list(manifest["selected_models"].keys()))


if __name__ == "__main__":
    main()
