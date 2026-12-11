"""Modules C & DH: Independent evaluation & LoRA contrastive pilot for shared BAAI/bge-small-en-v1.5."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)


def encode_texts(model, tokenizer, texts: list[str], device: str, max_len: int = 192, batch_size: int = 16) -> torch.Tensor:
    model.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[i : i + batch_size],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(device)
            out = model(**batch)
            # BGE uses [CLS] pooling + L2 normalization
            cls_emb = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
            embs.append(cls_emb.cpu())
    return torch.cat(embs, dim=0)


def eval_task_c_duplicates(model, tokenizer, val_rows: list[dict], device: str) -> dict[str, float]:
    e1 = encode_texts(model, tokenizer, [r["sentence1"] for r in val_rows], device)
    e2 = encode_texts(model, tokenizer, [r["sentence2"] for r in val_rows], device)
    sims = (e1 * e2).sum(dim=-1).numpy()
    scores = np.array([float(r["score"]) for r in val_rows])
    labels = np.array([int(r["binary_label"]) for r in val_rows])

    rho = float(spearmanr(scores, sims).statistic)
    auc = float(roc_auc_score(labels, sims))

    # Validation-calibrated threshold sweep (never hardcoded!)
    best_f1, best_tau = 0.0, 0.5
    for tau in np.linspace(0.45, 0.92, 24):
        f1 = float(f1_score(labels, (sims >= tau).astype(int), zero_division=0))
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)

    return {
        "spearman_rho": round(rho, 4),
        "roc_auc": round(auc, 4),
        "calibrated_f1": round(best_f1, 4),
        "calibrated_tau": round(best_tau, 3),
    }


def eval_task_dh_retrieval(
    model,
    tokenizer,
    val_pairs: list[dict],
    corpus_rows: list[dict],
    device: str,
) -> dict[str, float]:
    # Build validation corpus pool containing all gold docs + up to 600 distractors for fast CPU eval
    gold_ids = {r["doc_id"] for r in val_pairs}
    gold_docs = [c for c in corpus_rows if c["doc_id"] in gold_ids]
    distractors = [c for c in corpus_rows if c["doc_id"] not in gold_ids][:600]
    pool = gold_docs + distractors
    pool_ids = [c["doc_id"] for c in pool]

    q_texts = [r["query"] for r in val_pairs]
    d_texts = [f"{c['title']} {c['text']}" for c in pool]

    q_emb = encode_texts(model, tokenizer, q_texts, device)
    d_emb = encode_texts(model, tokenizer, d_texts, device)
    sim_mat = (q_emb @ d_emb.T).numpy()

    r5, r10, mrr10 = [], [], []
    for i, r in enumerate(val_pairs):
        ranked_idx = np.argsort(-sim_mat[i])[:10]
        ranked_doc_ids = [pool_ids[j] for j in ranked_idx]
        target = r["doc_id"]
        r5.append(1.0 if target in ranked_doc_ids[:5] else 0.0)
        r10.append(1.0 if target in ranked_doc_ids[:10] else 0.0)
        if target in ranked_doc_ids:
            rank = ranked_doc_ids.index(target) + 1
            mrr10.append(1.0 / rank)
        else:
            mrr10.append(0.0)

    return {
        "recall_at_5": round(float(np.mean(r5)), 4),
        "recall_at_10": round(float(np.mean(r10)), 4),
        "mrr_at_10": round(float(np.mean(mrr10)), 4),
        "pool_size": len(pool),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = setup_runtime()
    c_dir = PROCESSED_ROOT / "module_c_duplicates"
    dh_dir = PROCESSED_ROOT / "module_dh_scifact"

    c_train = read_jsonl(c_dir / "train.jsonl", limit=200 if args.mode == "pilot" else 4000)
    c_val = read_jsonl(c_dir / "validation.jsonl", limit=400 if args.mode == "pilot" else None)

    dh_train = read_jsonl(dh_dir / "train.jsonl", limit=200 if args.mode == "pilot" else None)
    dh_val = read_jsonl(dh_dir / "validation.jsonl")
    corpus = read_jsonl(dh_dir / "corpus.jsonl")

    model_id = "BAAI/bge-small-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModel.from_pretrained(model_id).to(device)

    # 1. Independent zero-shot baseline evaluation on both tasks
    base_c = eval_task_c_duplicates(base_model, tokenizer, c_val, device)
    base_dh = eval_task_dh_retrieval(base_model, tokenizer, dh_val, corpus, device)

    # 2. Wrap with PEFT LoRA for joint contrastive pilot
    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["query", "value"],
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    # Prepare joint positive pairs for MNRL + CosineMSE on labeled pairs
    pos_c = [(r["sentence1"], r["sentence2"]) for r in c_train if r["binary_label"] == 1]
    pos_dh = [(r["query"], f"{r['doc_title']} {r['doc_text']}") for r in dh_train]
    joint_pos = pos_c + pos_dh
    # Also keep graded Task C pairs for cosine MSE
    graded_c = [(r["sentence1"], r["sentence2"], float(r["score"])) for r in c_train]

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.01)

    def cls_encode(texts: list[str]) -> torch.Tensor:
        enc = tokenizer(texts, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
        out = model(**enc)
        return F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)

    history = []
    step = 0
    with MemoryTimer() as timer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            losses = []
            # In-batch MultipleNegativesRankingLoss on positive pairs
            for i in range(0, len(joint_pos), args.batch_size):
                batch = joint_pos[i : i + args.batch_size]
                if len(batch) < 2:
                    continue
                step += 1
                optimizer.zero_grad()
                e_a = cls_encode([b[0] for b in batch])
                e_b = cls_encode([b[1] for b in batch])
                logits = (e_a @ e_b.T) * 20.0
                targets = torch.arange(len(batch), device=device)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                timer.sample()

            # Graded cosine MSE pass on Task C pairs
            for i in range(0, len(graded_c), args.batch_size):
                batch = graded_c[i : i + args.batch_size]
                step += 1
                optimizer.zero_grad()
                e1 = cls_encode([b[0] for b in batch])
                e2 = cls_encode([b[1] for b in batch])
                cos_sim = (e1 * e2).sum(dim=-1)
                tgt = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                loss = F.mse_loss(cos_sim, tgt)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.item()))
                timer.sample()

            ft_c = eval_task_c_duplicates(model, tokenizer, c_val, device)
            ft_dh = eval_task_dh_retrieval(model, tokenizer, dh_val, corpus, device)
            history.append({
                "epoch": epoch,
                "step": step,
                "train_loss": round(float(np.mean(losses)), 4),
                "val_loss": round(1.0 - ft_dh["recall_at_5"], 4),
                "c_spearman": ft_c["spearman_rho"],
                "c_f1": ft_c["calibrated_f1"],
                "dh_recall5": ft_dh["recall_at_5"],
                "dh_mrr10": ft_dh["mrr_at_10"],
            })

    final_c = eval_task_c_duplicates(model, tokenizer, c_val, device)
    final_dh = eval_task_dh_retrieval(model, tokenizer, dh_val, corpus, device)

    # Check negative transfer (>1.5% drop vs base)
    c_drop = base_c["calibrated_f1"] - final_c["calibrated_f1"]
    dh_drop = base_dh["recall_at_5"] - final_dh["recall_at_5"]
    negative_transfer = bool(c_drop > 0.015 or dh_drop > 0.015)

    sec_per_pair_ep = timer.elapsed_sec / max(1, (len(joint_pos) + len(graded_c)) * args.epochs)
    est_full_minutes = round((sec_per_pair_ep * 12000 * 2) / 60.0, 1)

    ckpt_dir = CHECKPOINTS_ROOT / f"module_cdh_bge_lora_{args.mode}_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    report = {
        "module": "C & DH",
        "model": f"{model_id} + PEFT LoRA (r=8)",
        "mode": args.mode,
        "device": device,
        "trainable_params": trainable,
        "total_params": total,
        "joint_train_pairs": len(joint_pos) + len(graded_c),
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "est_full_12kx2ep_minutes_cpu": est_full_minutes,
        "baseline_off_the_shelf": {"task_c": base_c, "task_dh": base_dh},
        "finetuned_lora_val": {"task_c": final_c, "task_dh": final_dh},
        "negative_transfer_detected": negative_transfer,
        "recommendation": "Use separate task-specific LoRA adapters" if negative_transfer else "Joint LoRA safe or neutral/positive",
        "checkpoint_path": str(ckpt_dir),
    }
    paths = save_training_artifacts(f"module_cdh_bge_{args.mode}", history, report)
    report["artifacts"] = paths
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
