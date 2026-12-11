"""Modules F & H: Dual PEFT LoRA Pilots on google/flan-t5-small (quiz_gen & rag_qa with abstention)."""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import re

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import f1_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from ml_pipeline.utils import (
    CHECKPOINTS_ROOT,
    PROCESSED_ROOT,
    MemoryTimer,
    compute_rouge_l_f1,
    read_jsonl,
    save_training_artifacts,
    setup_runtime,
)

ABSTAIN_MSG = "Relevant information not found in the uploaded resources."


def format_quiz_sample(r: dict) -> tuple[str, str]:
    inp = f"generate mcq | context: {r['context'][:600]}"
    d = r["distractors"][:3]
    tgt = (
        f"Question: {r['question']} || "
        f"Answer: {r['correct_answer']} || "
        f"Distractor1: {d[0]} || "
        f"Distractor2: {d[1]} || "
        f"Distractor3: {d[2]}"
    )
    return inp, tgt


def _norm_option(opt: str) -> str:
    s = re.sub(r"^(?:the|a|an)\s+", "", opt.strip().lower())
    return re.sub(r"\s+", " ", s)


def _is_near_duplicate(cand: str, existing: list[str]) -> bool:
    nc = _norm_option(cand)
    if not nc:
        return True
    for ex in existing:
        ne = _norm_option(ex)
        if nc == ne or SequenceMatcher(None, nc, ne).ratio() >= 0.88:
            return True
    return False


def parse_quiz_structured_output(text: str) -> dict | None:
    """Parse T5 key-value MCQ output deterministically into validated JSON dict."""
    parts = [p.strip() for p in text.split("||")]
    fields: dict[str, str] = {}
    for part in parts:
        m = re.match(r"^(Question|Answer|Distractor1|Distractor2|Distractor3)\s*:\s*(.+)$", part, flags=re.IGNORECASE)
        if m:
            fields[m.group(1).lower()] = m.group(2).strip()
    q = fields.get("question", "")
    ans = fields.get("answer", "")
    unique_dists: list[str] = []
    for i in (1, 2, 3):
        cand = fields.get(f"distractor{i}", "")
        if cand and not _is_near_duplicate(cand, [ans, *unique_dists]):
            unique_dists.append(cand)
    if not q or not ans or len(unique_dists) < 2:
        return None
    return {"question": q, "correct_answer": ans, "distractors": unique_dists[:3]}


def generate_structured_mcq(model, tokenizer, context: str, device: str) -> dict | None:
    """Two-stage decoding: greedy Question+Answer, then forced-prefix diverse sampling for unique distractors."""
    inp = f"generate mcq | context: {context[:600]}"
    enc = tokenizer(inp, truncation=True, max_length=288, return_tensors="pt").to(device)
    with torch.no_grad():
        raw = tokenizer.decode(model.generate(**enc, max_new_tokens=96)[0], skip_special_tokens=True).strip()

    m_q = re.search(r"Question:\s*(.+?)\s*\|\|", raw)
    m_a = re.search(r"Answer:\s*(.+?)(?:\s*\|\||$)", raw)
    if not m_q or not m_a:
        return None
    q_txt, a_txt = m_q.group(1).strip(), m_a.group(1).strip()
    if not q_txt or not a_txt:
        return None

    dists: list[str] = []
    for m_d in re.finditer(r"Distractor\d+\s*:\s*([^|]+)", raw):
        cand = m_d.group(1).strip()
        if cand and not _is_near_duplicate(cand, [a_txt, *dists]):
            dists.append(cand)

    if len(dists) < 3:
        prefix_str = f"<pad> Question: {q_txt} || Answer: {a_txt} || Distractor1:"
        dec_ids = tokenizer(prefix_str, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            samp_ids = model.generate(
                **enc,
                decoder_input_ids=dec_ids,
                max_new_tokens=48,
                do_sample=True,
                top_p=0.92,
                top_k=50,
                temperature=0.9,
                num_return_sequences=6,
            )
        for s in tokenizer.batch_decode(samp_ids, skip_special_tokens=True):
            for m_d in re.finditer(r"Distractor\d+\s*:\s*([^|]+)", s):
                cand = m_d.group(1).strip()
                if cand and not _is_near_duplicate(cand, [a_txt, *dists]):
                    dists.append(cand)
                    if len(dists) >= 3:
                        break
            if len(dists) >= 3:
                break

    if len(dists) < 2:
        return None
    return {"question": q_txt, "correct_answer": a_txt, "distractors": dists[:3]}


def format_rag_sample(r: dict) -> tuple[str, str]:
    inp = (
        f"Answer strictly from context. If insufficient, reply '{ABSTAIN_MSG}' "
        f"Question: {r['question']} Context: [{r['title']}] {r['context'][:650]}"
    )
    tgt = r["answer"] if r["answerable"] and r["answer"] else ABSTAIN_MSG
    return inp, tgt


def eval_seq2seq(model, tokenizer, pairs: list[tuple[str, str]], device: str, is_rag: bool = False) -> dict[str, float]:
    model.eval()
    rouges, json_ok = [], []
    abstain_true, abstain_pred = [], []

    with torch.no_grad():
        for i in range(0, len(pairs), 8):
            batch = pairs[i : i + 8]
            enc = tokenizer(
                [b[0] for b in batch],
                padding=True,
                truncation=True,
                max_length=288,
                return_tensors="pt",
            ).to(device)
            out_ids = model.generate(**enc, max_new_tokens=72 if is_rag else 128)
            preds = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
            for pred, (_, tgt) in zip(preds, batch):
                pred = pred.strip()
                rouges.append(compute_rouge_l_f1(pred, tgt))
                if is_rag:
                    t_abs = int(ABSTAIN_MSG.lower() in tgt.lower())
                    p_abs = int("not found" in pred.lower() or "insufficient" in pred.lower())
                    abstain_true.append(t_abs)
                    abstain_pred.append(p_abs)
                else:
                    parsed = parse_quiz_structured_output(pred)
                    json_ok.append(1.0 if parsed is not None else 0.0)

    res = {"rouge_l_f1": round(float(np.mean(rouges)), 4)}
    if is_rag:
        res["abstention_f1"] = round(float(f1_score(abstain_true, abstain_pred, zero_division=0)), 4)
    else:
        res["structured_parse_rate"] = round(float(np.mean(json_ok)), 4)
    return res


def run_lora_pilot(
    task_name: str,
    train_pairs: list[tuple[str, str]],
    val_pairs: list[tuple[str, str]],
    is_rag: bool,
    epochs: int,
    batch_size: int,
    device: str,
) -> dict:
    model_id = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)

    baseline_val = eval_seq2seq(base_model, tokenizer, val_pairs, device, is_rag=is_rag)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q", "v"],
    )
    model = get_peft_model(base_model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)

    history = []
    step = 0
    with MemoryTimer() as timer:
        for epoch in range(1, epochs + 1):
            model.train()
            ep_losses = []
            for i in range(0, len(train_pairs), batch_size):
                batch = train_pairs[i : i + batch_size]
                enc = tokenizer(
                    [b[0] for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=288,
                    return_tensors="pt",
                ).to(device)
                lbls = tokenizer(
                    [b[1] for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=80,
                    return_tensors="pt",
                ).input_ids.to(device)
                lbls[lbls == tokenizer.pad_token_id] = -100

                step += 1
                optimizer.zero_grad()
                out = model(**enc, labels=lbls)
                out.loss.backward()
                optimizer.step()
                ep_losses.append(float(out.loss.item()))
                timer.sample()

            val_metrics = eval_seq2seq(model, tokenizer, val_pairs, device, is_rag=is_rag)
            history.append({
                "epoch": epoch,
                "step": step,
                "train_loss": round(float(np.mean(ep_losses)), 4),
                "val_loss": round(1.0 - val_metrics["rouge_l_f1"], 4),
                **val_metrics,
            })

    ckpt_dir = CHECKPOINTS_ROOT / f"flant5_small_{task_name}_v1"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)

    # Reload smoke test
    reloaded = PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained(model_id), ckpt_dir).to(device)
    reloaded.eval()
    with torch.no_grad():
        inp_t = tokenizer(val_pairs[0][0], truncation=True, max_length=288, return_tensors="pt").to(device)
        smoke_out = tokenizer.decode(
            reloaded.generate(**inp_t, max_new_tokens=72 if is_rag else 128)[0],
            skip_special_tokens=True,
        )

    sec_per_sample_ep = timer.elapsed_sec / max(1, len(train_pairs) * epochs)
    est_5k_3ep_min = round((sec_per_sample_ep * 5000 * 3) / 60.0, 1)

    report = {
        "task": task_name,
        "model": f"{model_id} + LoRA (r=8, q/v)",
        "device": device,
        "trainable_params": trainable,
        "total_params": total,
        "train_samples": len(train_pairs),
        "val_samples": len(val_pairs),
        "epochs": epochs,
        "elapsed_sec": timer.elapsed_sec,
        "peak_ram_mb": timer.peak_ram,
        "est_full_5000x3ep_minutes_cpu": est_5k_3ep_min,
        "baseline_zeroshot_val": baseline_val,
        "finetuned_lora_val": history[-1],
        "smoke_inference_preview": smoke_out[:180],
        "checkpoint_path": str(ckpt_dir),
    }
    run_tag = f"module_fh_{task_name}" if task_name.endswith("_full") else f"module_fh_{task_name}_pilot"
    paths = save_training_artifacts(run_tag, history, report)
    report["artifacts"] = paths
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["quiz_gen", "rag_qa", "both"], default="both")
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    device = setup_runtime()
    data_dir = PROCESSED_ROOT / "module_fh_qa"
    results = {}

    if args.task in ("quiz_gen", "both"):
        tr_lim = 180 if args.mode == "pilot" else None
        va_lim = 60 if args.mode == "pilot" else 400
        sciq_tr = [format_quiz_sample(r) for r in read_jsonl(data_dir / "sciq_train.jsonl", limit=tr_lim)]
        sciq_va = [format_quiz_sample(r) for r in read_jsonl(data_dir / "sciq_validation.jsonl", limit=va_lim)]
        results["quiz_gen"] = run_lora_pilot(
            f"quiz_gen_{args.mode}" if args.mode == "full" else "quiz_gen",
            sciq_tr, sciq_va, False, args.epochs, args.batch_size, device
        )

    if args.task in ("rag_qa", "both"):
        sq_tr_raw = read_jsonl(data_dir / "squadv2_train.jsonl", limit=400 if args.mode == "pilot" else None)
        if args.mode == "pilot":
            ans = [r for r in sq_tr_raw if r["answerable"]][:120]
            unans = [r for r in sq_tr_raw if not r["answerable"]][:60]
            sq_tr = [format_rag_sample(r) for r in (ans + unans)]
        else:
            sq_tr = [format_rag_sample(r) for r in sq_tr_raw]

        sq_va_raw = read_jsonl(data_dir / "squadv2_validation.jsonl", limit=200 if args.mode == "pilot" else 500)
        if args.mode == "pilot":
            va_ans = [r for r in sq_va_raw if r["answerable"]][:40]
            va_unans = [r for r in sq_va_raw if not r["answerable"]][:20]
            sq_va = [format_rag_sample(r) for r in (va_ans + va_unans)]
        else:
            sq_va = [format_rag_sample(r) for r in sq_va_raw]
        results["rag_qa"] = run_lora_pilot(
            f"rag_qa_{args.mode}" if args.mode == "full" else "rag_qa",
            sq_tr, sq_va, True, args.epochs, args.batch_size, device
        )

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
