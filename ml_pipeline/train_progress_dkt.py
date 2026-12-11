"""Module G Stage-2: Topic-Embedding-Conditioned GRU-DKT Pilot vs. XGBoost & LogReg Baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from transformers import AutoModel, AutoTokenizer

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)


class SemanticGRUDKT(nn.Module):
    """Compact GRU-DKT conditioned on 384-d semantic topic embeddings for unseen-topic transfer."""

    def __init__(self, topic_dim: int = 384, hidden_dim: int = 64) -> None:
        super().__init__()
        self.topic_proj = nn.Linear(topic_dim, 64)
        # Input at step t: [projected_prev_topic(64), prev_correct_onehot(2), prior_stats(3)]
        self.gru = nn.GRU(input_size=64 + 2 + 3, hidden_size=hidden_dim, batch_first=True)
        # Predict mastery for target topic embedding at current step
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + 64, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, seq_x: torch.Tensor, target_topic_emb: torch.Tensor) -> torch.Tensor:
        # seq_x: [B, T, 69], target_topic_emb: [B, T, 384]
        h_seq, _ = self.gru(seq_x)
        t_proj = F.relu(self.topic_proj(target_topic_emb))
        logits = self.head(torch.cat([h_seq, t_proj], dim=-1)).squeeze(-1)
        return logits


def embed_topic_names(names: list[str], device: str) -> dict[str, np.ndarray]:
    """Encode topic/skill names once using BGE-small-en-v1.5."""
    tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
    enc_model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(device)
    enc_model.eval()
    unique = sorted(set(names))
    mapping: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for i in range(0, len(unique), 32):
            batch_txt = unique[i : i + 32]
            inp = tok(batch_txt, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = enc_model(**inp)
            vec = F.normalize(out.last_hidden_state[:, 0], p=2, dim=-1).cpu().numpy()
            for name, v in zip(batch_txt, vec):
                mapping[name] = v
    return mapping


def build_sequences(
    rows: list[dict],
    topic_embs: dict[str, np.ndarray],
    user_key: str,
    topic_key: str,
    target_key: str,
    max_len: int = 40,
) -> list[dict]:
    by_user: dict[str, list[dict]] = {}
    for r in rows:
        by_user.setdefault(str(r[user_key]), []).append(r)

    seqs = []
    for uid, items in by_user.items():
        if len(items) < 2:
            continue
        items = items[:max_len]
        t_embs = np.stack([topic_embs[str(r[topic_key])] for r in items], axis=0).astype(np.float32)
        targets = np.array([float(r[target_key]) for r in items], dtype=np.float32)
        stats = np.array(
            [
                [
                    min(1.0, float(r.get("prior_attempts", 0)) / 10.0),
                    float(r.get("prior_mean_score", r.get("prior_student_acc", 0.5))),
                    float(r.get("prior_last_score", r.get("prior_skill_acc", 0.5))),
                ]
                for r in items
            ],
            dtype=np.float32,
        )
        # Shifted previous outcome for causal step t
        prev_y = np.zeros((len(items), 2), dtype=np.float32)
        for t in range(1, len(items)):
            prev_y[t, int(targets[t - 1])] = 1.0
        seqs.append({"uid": uid, "t_embs": t_embs, "prev_y": prev_y, "stats": stats, "targets": targets})
    return seqs


def run_dkt_eval(model: SemanticGRUDKT, seqs: list[dict], device: str) -> dict[str, float]:
    model.eval()
    all_probs, all_trues = [], []
    with torch.no_grad():
        for s in seqs:
            t_emb = torch.tensor(s["t_embs"], device=device).unsqueeze(0)
            t_proj = F.relu(model.topic_proj(t_emb))
            prev_proj = torch.cat([torch.zeros_like(t_proj[:, :1, :]), t_proj[:, :-1, :]], dim=1)
            prev_y = torch.tensor(s["prev_y"], device=device).unsqueeze(0)
            stats = torch.tensor(s["stats"], device=device).unsqueeze(0)
            seq_x = torch.cat([prev_proj, prev_y, stats], dim=-1)
            probs = torch.sigmoid(model(seq_x, t_emb)).squeeze(0).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_trues.extend(s["targets"].tolist())

    y_t = np.array(all_trues)
    y_p = np.array(all_probs)
    preds = (y_p >= 0.5).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 4),
        "accuracy": round(float(accuracy_score(y_t, preds)), 4),
        "brier_score": round(float(brier_score_loss(y_t, y_p)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["oulad", "assistments"], default="oulad")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    device = setup_runtime()
    if args.dataset == "oulad":
        d_dir = PROCESSED_ROOT / "module_g_oulad"
        tr_rows = read_jsonl(d_dir / "train.jsonl", limit=6000)
        va_rows = read_jsonl(d_dir / "validation.jsonl", limit=2500)
        unseen_rows = read_jsonl(d_dir / "test_unseen_course_GGG.jsonl", limit=2000)
        user_key, topic_key, target_key = "id_student", "code_module", "target_pass"
        unseen_label = "unseen_course_GGG"
    else:
        d_dir = PROCESSED_ROOT / "module_g_assistments"
        tr_rows = read_jsonl(d_dir / "train.jsonl", limit=8000)
        va_rows = read_jsonl(d_dir / "validation.jsonl", limit=3000)
        unseen_rows = read_jsonl(d_dir / "test_unseen_skills.jsonl", limit=2000)
        user_key, topic_key, target_key = "user_id", "skill_name", "target_correct"
        unseen_label = "unseen_skills"

    all_topics = [str(r[topic_key]) for r in (tr_rows + va_rows + unseen_rows)]
    topic_embs = embed_topic_names(all_topics, device)

    tr_seqs = build_sequences(tr_rows, topic_embs, user_key, topic_key, target_key)
    va_seqs = build_sequences(va_rows, topic_embs, user_key, topic_key, target_key)
    unseen_seqs = build_sequences(unseen_rows, topic_embs, user_key, topic_key, target_key)

    model = SemanticGRUDKT(topic_dim=384, hidden_dim=64).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    history = []
    step = 0
    with MemoryTimer() as timer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            ep_losses = []
            for s in tr_seqs:
                step += 1
                optimizer.zero_grad()
                t_emb = torch.tensor(s["t_embs"], device=device).unsqueeze(0)
                t_proj = F.relu(model.topic_proj(t_emb))
                prev_proj = torch.cat([torch.zeros_like(t_proj[:, :1, :]), t_proj[:, :-1, :]], dim=1)
                prev_y = torch.tensor(s["prev_y"], device=device).unsqueeze(0)
                stats = torch.tensor(s["stats"], device=device).unsqueeze(0)
                seq_x = torch.cat([prev_proj, prev_y, stats], dim=-1)
                tgt = torch.tensor(s["targets"], device=device).unsqueeze(0)
                logits = model(seq_x, t_emb)
                loss = F.binary_cross_entropy_with_logits(logits, tgt)
                loss.backward()
                optimizer.step()
                ep_losses.append(float(loss.item()))
                timer.sample()

            va_m = run_dkt_eval(model, va_seqs, device)
            history.append({
                "epoch": epoch,
                "step": step,
                "train_loss": round(float(np.mean(ep_losses)), 4),
                "val_loss": round(1.0 - va_m["roc_auc"], 4),
                "val_roc_auc": va_m["roc_auc"],
                "val_brier": va_m["brier_score"],
            })

    unseen_m = run_dkt_eval(model, unseen_seqs, device)
    ckpt_dir = CHECKPOINTS_ROOT / f"module_g_grudkt_{args.dataset}_pilot_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "gru_dkt.pt"
    torch.save(model.state_dict(), ckpt_path)

    report = {
        "module": "G-Stage2",
        "dataset": args.dataset,
        "model": "SemanticGRUDKT (384-d BGE topic-embedding conditioned, hidden=64)",
        "trainable_params": trainable,
        "train_sequences": len(tr_seqs),
        "val_sequences": len(va_seqs),
        f"{unseen_label}_sequences": len(unseen_seqs),
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "final_val": history[-1],
        f"test_{unseen_label}": unseen_m,
        "checkpoint_path": str(ckpt_path),
    }
    paths = save_training_artifacts(f"module_g_grudkt_{args.dataset}_pilot", history, report)
    report["artifacts"] = paths
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
