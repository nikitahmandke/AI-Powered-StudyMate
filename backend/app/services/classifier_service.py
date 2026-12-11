"""Fine-tuned DistilBERT material subject & type classification service."""

from __future__ import annotations

from dataclasses import dataclass

from app.services.model_loader import get_model_manager


@dataclass(frozen=True)
class ClassificationResult:
    predicted_subject: str
    confidence: float
    material_type: str
    low_confidence_warning: bool
    top_k: list[tuple[str, float]]


def infer_material_type(doc_format: str, filename: str, ocr_used: bool, sample_text: str) -> str:
    """Classify study material format/role cleanly using format and word-bounded content cues."""
    import re

    low_name = filename.lower()
    low_txt = sample_text[:1200].lower()
    if doc_format == "image" or (ocr_used and "handwrit" in low_name):
        return "handwritten_notes"
    if doc_format == "pptx" or "slide" in low_name:
        return "slides"
    qbank_re = re.compile(r"\b(?:question\s*bank|question\s*paper|exam(?:s|ination)?|mcq(?:s)?|quiz(?:zes)?|marks\s*scheme)\b")
    if qbank_re.search(low_name) or qbank_re.search(low_txt):
        return "question_bank"
    if re.search(r"\bchapter\b", low_txt) and len(sample_text) > 1200:
        return "textbook"
    if ocr_used and doc_format == "pdf":
        return "scanned_notes"
    return "lecture_notes"


def classify_material_text(
    text: str,
    doc_format: str,
    filename: str,
    ocr_used: bool = False,
    low_conf_threshold: float = 0.55,
) -> ClassificationResult:
    """Run fine-tuned DistilBERT classifier (return_token_type_ids=False) on representative document text."""
    snippet = text[:2000].strip()
    mat_type = infer_material_type(doc_format, filename, ocr_used, snippet)
    if len(snippet) < 15:
        return ClassificationResult(
            predicted_subject="unclassified",
            confidence=0.0,
            material_type=mat_type,
            low_confidence_warning=True,
            top_k=[],
        )

    tok, model = get_model_manager().get_classifier()
    import torch
    import torch.nn.functional as F

    enc = tok(
        snippet,
        truncation=True,
        max_length=160,
        return_token_type_ids=False,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**enc).logits[0]
        probs = F.softmax(logits, dim=-1).cpu().numpy()

    top_indices = probs.argsort()[::-1][:3]
    top_k = [(str(model.config.id2label[int(i)]), round(float(probs[int(i)]), 4)) for i in top_indices]
    best_label, best_conf = top_k[0]

    return ClassificationResult(
        predicted_subject=best_label,
        confidence=best_conf,
        material_type=mat_type,
        low_confidence_warning=best_conf < low_conf_threshold,
        top_k=top_k,
    )
