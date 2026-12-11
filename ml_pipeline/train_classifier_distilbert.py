"""Module B: Material Subject Classifier — TF-IDF Baseline vs. DistilBERT (Bottom-4 Layers Frozen) Pilot."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)


class TextClsDataset(Dataset):
    def __init__(self, rows: list[dict], label2id: dict[str, int], tokenizer, max_len: int = 160):
        self.encodings = tokenizer(
            [r["text"] for r in rows],
            truncation=True,
            padding=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.labels = torch.tensor([label2id[r["label"]] for r in rows], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def eval_distilbert(model, loader, device: str) -> tuple[float, float, float]:
    model.eval()
    total_loss = 0.0
    preds, trues = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            total_loss += float(out.loss.item()) * len(batch["labels"])
            preds.extend(out.logits.argmax(dim=-1).cpu().tolist())
            trues.extend(batch["labels"].cpu().tolist())
    n = max(1, len(trues))
    return (
        round(total_loss / n, 4),
        round(float(accuracy_score(trues, preds)), 4),
        round(float(f1_score(trues, preds, average="macro", zero_division=0)), 4),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = setup_runtime()
    data_dir = PROCESSED_ROOT / "module_b_classifier"
    full_train = read_jsonl(data_dir / "train.jsonl")
    full_val = read_jsonl(data_dir / "validation.jsonl")

    labels = sorted({r["label"] for r in full_train})
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    # 1. Baseline: TF-IDF + Logistic Regression on same pilot/full subset for fair comparison
    train_rows = full_train[:400] if args.mode == "pilot" else full_train
    val_rows = full_val[:150] if args.mode == "pilot" else full_val

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=15000, stop_words="english")
    X_tr_tf = vec.fit_transform([r["text"] for r in train_rows])
    X_va_tf = vec.transform([r["text"] for r in val_rows])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(X_tr_tf, [label2id[r["label"]] for r in train_rows])
    base_preds = clf.predict(X_va_tf)
    base_trues = [label2id[r["label"]] for r in val_rows]
    baseline_val = {
        "accuracy": round(float(accuracy_score(base_trues, base_preds)), 4),
        "macro_f1": round(float(f1_score(base_trues, base_preds, average="macro", zero_division=0)), 4),
    }

    # 2. DistilBERT with embeddings + bottom 4 transformer layers frozen
    model_id = "distilbert/distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=len(labels), id2label=id2label, label2id=label2id
    ).to(device)

    for p in model.distilbert.embeddings.parameters():
        p.requires_grad = False
    for layer in model.distilbert.transformer.layer[:4]:
        for p in layer.parameters():
            p.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    train_ds = TextClsDataset(train_rows, label2id, tokenizer, max_len=160)
    val_ds = TextClsDataset(val_rows, label2id, tokenizer, max_len=160)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=16)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, weight_decay=0.01)

    history = []
    step = 0
    with MemoryTimer() as timer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            ep_loss = 0.0
            for batch in train_loader:
                step += 1
                optimizer.zero_grad()
                batch = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch)
                out.loss.backward()
                optimizer.step()
                ep_loss += float(out.loss.item())
                timer.sample()
            tr_loss = round(ep_loss / max(1, len(train_loader)), 4)
            va_loss, va_acc, va_f1 = eval_distilbert(model, val_loader, device)
            history.append({
                "epoch": epoch,
                "step": step,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_accuracy": va_acc,
                "val_macro_f1": va_f1,
            })

    # Extrapolate full CPU duration (3,025 train samples, 3 epochs)
    sec_per_sample_epoch = timer.elapsed_sec / max(1, len(train_rows) * args.epochs)
    est_full_minutes = round((sec_per_sample_epoch * len(full_train) * 3) / 60.0, 1)

    ckpt_dir = CHECKPOINTS_ROOT / f"module_b_distilbert_{args.mode}_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    # Reload inference smoke check
    reloaded = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    reloaded.eval()
    with torch.no_grad():
        sample_in = tokenizer(val_rows[0]["text"], truncation=True, max_length=160, return_tensors="pt").to(device)
        pred_label = id2label[int(reloaded(**sample_in).logits.argmax(dim=-1).item())]

    report = {
        "module": "B",
        "model": f"{model_id} (frozen embeddings + bottom 4 layers)",
        "mode": args.mode,
        "device": device,
        "num_classes": len(labels),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "epochs": args.epochs,
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "est_full_3025x3ep_minutes_cpu": est_full_minutes,
        "baseline_tfidf_val": baseline_val,
        "final_val": history[-1],
        "smoke_inference_pred": pred_label,
        "checkpoint_path": str(ckpt_dir),
    }
    paths = save_training_artifacts(f"module_b_distilbert_{args.mode}", history, report)
    report["artifacts"] = paths
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
