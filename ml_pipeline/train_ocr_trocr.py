"""Module A: Handwritten OCR — Tesseract Baseline vs. TrOCR-Small (Frozen Vision Encoder + LoRA Decoder)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytesseract
import torch
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    compute_cer_wer,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)

TESS_PATH = Path("D:/Tools/Tesseract-OCR/tesseract.exe")


def eval_trocr(model, processor, val_rows: list[dict], device: str, max_new_tokens: int = 48) -> dict[str, float]:
    model.eval()
    preds, refs = [], []
    with torch.no_grad():
        for r in val_rows:
            img = Image.open(r["image_path"]).convert("RGB")
            px = processor(images=img, return_tensors="pt").pixel_values.to(device)
            gen_ids = model.generate(px, max_new_tokens=max_new_tokens)
            txt = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
            preds.append(txt)
            refs.append(r["text"])
    return compute_cer_wer(preds, refs)


def eval_tesseract(val_rows: list[dict]) -> dict[str, float]:
    if not TESS_PATH.exists():
        return {"cer": -1.0, "wer": -1.0, "note": "Tesseract not found"}
    pytesseract.pytesseract.tesseract_cmd = str(TESS_PATH)
    preds, refs = [], []
    for r in val_rows:
        img = Image.open(r["image_path"]).convert("L")
        txt = pytesseract.image_to_string(img, config="--psm 7").strip()
        preds.append(txt)
        refs.append(r["text"])
    return compute_cer_wer(preds, refs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    device = setup_runtime()
    data_dir = PROCESSED_ROOT / "module_a_iam"
    train_rows = read_jsonl(data_dir / "train.jsonl", limit=120 if args.mode == "pilot" else None)
    val_rows = read_jsonl(data_dir / "validation.jsonl", limit=50 if args.mode == "pilot" else None)

    # 1. Baselines: Tesseract 5.4.0 + Zero-shot TrOCR-small
    tess_val = eval_tesseract(val_rows)

    model_id = "microsoft/trocr-small-handwritten"
    processor = TrOCRProcessor.from_pretrained(model_id, use_fast=False)
    model = VisionEncoderDecoderModel.from_pretrained(model_id).to(device)
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    zeroshot_val = eval_trocr(model, processor, val_rows, device)

    # 2. Freeze DeiT vision encoder completely + apply LoRA on decoder attention projections
    for p in model.encoder.parameters():
        p.requires_grad = False

    # Inspect decoder projection layer names dynamically
    dec_linear_names = {n.split(".")[-1] for n, m in model.decoder.named_modules() if isinstance(m, torch.nn.Linear)}
    target_mods = [m for m in ("q_proj", "v_proj", "query", "value") if m in dec_linear_names]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=target_mods,
    )
    model.decoder = get_peft_model(model.decoder, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.01)

    history = []
    step = 0
    with MemoryTimer() as timer:
        for epoch in range(1, args.epochs + 1):
            model.train()
            ep_losses = []
            for i in range(0, len(train_rows), args.batch_size):
                batch_rows = train_rows[i : i + args.batch_size]
                imgs = [Image.open(r["image_path"]).convert("RGB") for r in batch_rows]
                px = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
                lbls = processor.tokenizer(
                    [r["text"] for r in batch_rows],
                    padding=True,
                    truncation=True,
                    max_length=48,
                    return_tensors="pt",
                ).input_ids.to(device)
                lbls[lbls == processor.tokenizer.pad_token_id] = -100

                step += 1
                optimizer.zero_grad()
                out = model(pixel_values=px, labels=lbls)
                out.loss.backward()
                optimizer.step()
                ep_losses.append(float(out.loss.item()))
                timer.sample()

            val_metrics = eval_trocr(model, processor, val_rows, device)
            history.append({
                "epoch": epoch,
                "step": step,
                "train_loss": round(float(np.mean(ep_losses)), 4),
                "val_loss": val_metrics["cer"],
                "val_cer": val_metrics["cer"],
                "val_wer": val_metrics["wer"],
            })

    sec_per_line_ep = timer.elapsed_sec / max(1, len(train_rows) * args.epochs)
    est_full_minutes = round((sec_per_line_ep * 2000 * 3) / 60.0, 1)

    ckpt_dir = CHECKPOINTS_ROOT / f"module_a_trocr_lora_{args.mode}_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.decoder.save_pretrained(ckpt_dir / "decoder_lora")
    processor.save_pretrained(ckpt_dir)

    report = {
        "module": "A",
        "model": f"{model_id} (frozen DeiT encoder + decoder LoRA on {target_mods})",
        "mode": args.mode,
        "device": device,
        "trainable_params": trainable,
        "total_params": total,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "epochs": args.epochs,
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "est_full_2000x3ep_minutes_cpu": est_full_minutes,
        "baseline_tesseract_val": tess_val,
        "baseline_zeroshot_trocr_val": zeroshot_val,
        "finetuned_lora_val": history[-1],
        "checkpoint_path": str(ckpt_dir),
    }
    paths = save_training_artifacts(f"module_a_trocr_{args.mode}", history, report)
    report["artifacts"] = paths
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
