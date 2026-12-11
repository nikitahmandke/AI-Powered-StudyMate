"""Local CPU multilingual normalization & Hindi/Hinglish-to-English translation preserving originals and technical terms."""

from __future__ import annotations

import gc
import re
import threading
from typing import Any, Optional

from app.core.config import get_settings

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")

# General academic / CS & spoken-lecture English loanwords commonly emitted in Devanagari by Hindi ASR captions
_PHONETIC_LOANWORD_MAP: dict[str, str] = {
    "डियर": "dear",
    "स्टूडेंट्स": "students",
    "स्टूडेंट": "student",
    "वेलकम": "welcome",
    "वीडियो": "video",
    "एक्सप्लेन": "explain",
    "व्हाट": "what",
    "इज": "is",
    "एक्चुअल": "actual",
    "एक्चुअली": "actually",
    "टॉपिक": "topic",
    "गाइज": "guys",
    "गाइस": "guys",
    "करिकुलम": "curriculum",
    "पॉइंट": "point",
    "व्यू": "view",
    "इंपोर्टेंट": "important",
    "इंपॉर्टेंट": "important",
    "साइबर": "cyber",
    "सिक्योरिटी": "security",
    "साइबरसिक्योरिटी": "cybersecurity",
    "अवेयरनेस": "awareness",
    "अवेयर": "aware",
    "सोसाइटी": "society",
    "अटैक": "attack",
    "अटैक्स": "attacks",
    "पॉपुलर": "popular",
    "कॉमन": "common",
    "इलिटरेट": "illiterate",
    "लिटरेट": "literate",
    "सिटीज": "cities",
    "लिमिटेड": "limited",
    "फिशिंग": "phishing",
    "फ़िशिंग": "phishing",
    "इवॉल्व": "involves",
    "इंवॉल्व": "involves",
    "इवॉल्व्स": "involves",
    "सेंडिंग": "sending",
    "फ्रॉड": "fraudulent",
    "फ्राडुलेंट": "fraudulent",
    "फ्रॉडुलेंट": "fraudulent",
    "ईमेल": "email",
    "मैसेज": "message",
    "मैसेजेस": "messages",
    "वेबसाइट": "website",
    "वेबसाइट्स": "websites",
    "कॉल": "call",
    "कॉल्स": "calls",
    "लेजिटीमेट": "legitimate",
    "लेजिटिमेट": "legitimate",
    "लेजिटिमेसी": "legitimate",
    "मिमिक": "mimic",
    "इंडिविजुअल": "individuals",
    "इंडिविजुअल्स": "individuals",
    "रिवील": "reveal",
    "रेलव": "reveal",
    "सेंसिटिव": "sensitive",
    "इंफॉर्मेशन": "information",
    "इन्फॉर्मेशन": "information",
    "पासवर्ड": "password",
    "पासवर्ड्स": "passwords",
    "पिन": "PIN",
    "क्रेडिट": "credit",
    "डेबिट": "debit",
    "कार्ड": "card",
    "नंबर": "number",
    "लिंक": "link",
    "अकाउंट": "account",
    "ब्लॉक": "blocked",
    "ब्लॉक्ड": "blocked",
    "अपडेट": "update",
    "डिटेल": "detail",
    "डिटेल्स": "details",
    "डिजिटाइजेशन": "digitization",
    "फ्लज": "flaws",
    "प्रॉब्लम्स": "problems",
    "एग्जांपल": "example",
    "एग्जांपल्स": "examples",
    "कस्टमर": "customer",
    "केवाईसी": "KYC",
    "ओटीपी": "OTP",
    "पैन": "PAN",
    "यूआरएल": "URL",
    "लॉग": "log",
    "सबमिट": "submit",
    "डेटा": "data",
    "ब्रीच": "breach",
    "इंटरनल": "internal",
    "ऑनलाइन": "online",
    "बैंक": "bank",
    "बैंक्स": "banks",
    "सिस्टम": "system",
    "नेटवर्क": "network",
    "सॉफ्टवेयर": "software",
    "हार्डवेयर": "hardware",
    "प्रोटोकॉल": "protocol",
    "एल्गोरिदम": "algorithm",
    "कोड": "code",
    "प्रोग्राम": "program",
    "फंक्शन": "function",
    "मेमोरी": "memory",
    "प्रोसेस": "process",
    "सर्वर": "server",
    "क्लाइंट": "client",
    "इंक्रिप्शन": "encryption",
    "डिक्रिप्शन": "decryption",
    "मैलवेयर": "malware",
    "रैनसमवेयर": "ransomware",
    "फ़ायरवॉल": "firewall",
    "फायरवॉल": "firewall",
    "पेनेट्रेशन": "penetration",
    "टेस्टिंग": "testing",
    "रेकॉनिसेंस": "reconnaissance",
    "स्कैनिंग": "scanning",
    "वल्नरेबिलिटी": "vulnerability",
    "ऑथेंटिकेशन": "authentication",
    "ऑथेंटिकेट": "authentic",
    "आइडेंटिटी": "identity",
    "टूल": "tool",
    "टूल्स": "tools",
    "टेक्नीक": "technique",
    "मॉडल": "model",
    "इंटरनेट": "internet",
    "यूजर": "user",
    "यूजरनेम": "username",
    "फीचर": "feature",
    "प्रोएक्टिवली": "proactively",
    "मल्टीपल": "multiple",
    "फ़ॉलो": "follow",
    "थैंक": "thank",
    "थैंक्स": "thanks",
    "सब्सक्राइब": "subscribe",
    "लाइक": "like",
    "शेयर": "share",
    "कमेंट": "comment",
    "चैनल": "channel",
    "ट्रस्ट": "trust",
    "भरोसा": "trust",
    "इट": "it",
    "दैट": "that",
    "वंस": "ones",
    "टू": "to",
    "ट्रिक": "trick",
    "सो": "so",
    "दे": "they",
    "विल": "will",
    "आल्सो": "also",
    "दिस": "this",
    "इवन": "even",
    "सच": "such",
    "एज": "as",
    "काइंड": "kind",
    "ऑफ": "of",
    "द": "the",
    "एट": "and",
    "डेली": "daily",
    "बेसिस": "basis",
    "न्यूज": "news",
    "पेपर": "paper",
    "पेपर्स": "papers",
    "पॉलिसी": "policy",
    "एक्टिवेटेड": "activated",
    "डीएक्टिवेट": "deactivate",
    "प्रीमियम": "premium",
    "एंड": "and",
    "फॉर": "for",
    "इन": "in",
    "ऑन": "on",
    "विद": "with",
    "फ्रॉम": "from",
    "अबाउट": "about",
    "यूज": "use",
    "यूजिंग": "using",
    "अटैकर": "attacker",
    "सिंपल": "simple",
    "रिक्वेस्ट": "request",
    "रिस्पॉन्स": "response",
    "पेज": "page",
    "फाइल्स": "files",
    "फाइल": "file",
    "ब्राउजर": "browser",
}

_SINGLE_HI_CONNECTOR: dict[str, str] = {
    "में": "in",
    "या": "or",
    "और": "and",
    "जैसे": "such as",
    "ताकि": "so that",
    "लेकिन": "but",
    "क्योंकि": "because",
    "मतलब": "meaning",
    "अगर": "if",
    "तो": "then",
    "कि": "that",
    "की": "of",
    "के": "of",
    "का": "of",
    "को": "to",
    "से": "from",
    "पर": "on",
    "यह": "this",
    "ये": "these",
    "वो": "that",
    "वे": "they",
    "है": "is",
    "हैं": "are",
    "था": "was",
    "थे": "were",
}

_TRANSLATOR_LOCK = threading.Lock()
_MARIAN_BUNDLE: Optional[tuple[Any, Any]] = None


def detect_script_language(text: str) -> str:
    """Detect whether text is primarily English ('en'), Devanagari Hindi ('hi'), or Hinglish ('hi-en')."""
    if not text or not text.strip():
        return "en"
    dev_cnt = len(_DEVANAGARI_RE.findall(text))
    lat_cnt = len(_LATIN_ALPHA_RE.findall(text))
    total = dev_cnt + lat_cnt
    if total == 0:
        return "en"
    ratio_dev = dev_cnt / float(total)
    if ratio_dev >= 0.45:
        return "hi"
    if ratio_dev >= 0.12:
        return "hi-en"
    return "en"


def _pre_normalize_hinglish_loanwords(text: str) -> str:
    """Replace Devanagari-transliterated English technical terms before Hindi->English NMT."""
    tokens = re.split(r"(\s+|[.,!?;:\"'()\[\]]+)", text)
    out: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        clean = tok.strip()
        if clean in _PHONETIC_LOANWORD_MAP:
            out.append(_PHONETIC_LOANWORD_MAP[clean])
        else:
            out.append(tok)
    return "".join(out)


def _get_marian_hi_en() -> tuple[Any, Any]:
    """Lazy-load Helsinki-NLP/opus-mt-hi-en from D: HuggingFace cache (local-first)."""
    global _MARIAN_BUNDLE
    with _TRANSLATOR_LOCK:
        if _MARIAN_BUNDLE is None:
            import torch
            from transformers import MarianMTModel, MarianTokenizer

            settings = get_settings()
            if not torch.cuda.is_available():
                torch.set_num_threads(min(settings.cpu_threads, 8))
            mid = "Helsinki-NLP/opus-mt-hi-en"
            try:
                tok = MarianTokenizer.from_pretrained(mid, local_files_only=True)
                mod = MarianMTModel.from_pretrained(mid, local_files_only=True).to("cpu")
            except Exception:
                tok = MarianTokenizer.from_pretrained(mid)
                mod = MarianMTModel.from_pretrained(mid).to("cpu")
            mod.eval()
            _MARIAN_BUNDLE = (tok, mod)
        return _MARIAN_BUNDLE


def unload_translator() -> None:
    """Free local MarianMT weights from RAM when finished."""
    global _MARIAN_BUNDLE
    with _TRANSLATOR_LOCK:
        _MARIAN_BUNDLE = None
    gc.collect()


def translate_hi_to_en_text(text: str, max_chars_per_batch: int = 380) -> str:
    """Translate Hindi / Hinglish text cleanly into English via interleaved Devanagari-only MarianMT spans."""
    if not text or not text.strip():
        return text
    lang = detect_script_language(text)
    if lang == "en":
        return text

    import torch

    pre = _pre_normalize_hinglish_loanwords(text)
    # Replace isolated 1-word Hindi postpositions only when sitting right between Latin tokens so MarianMT never sees 1-word context
    pre_toks = pre.split()
    norm_toks: list[str] = []
    for idx, tk in enumerate(pre_toks):
        bare = tk.strip("।,.!?")
        prev_lat = idx > 0 and bool(_LATIN_ALPHA_RE.search(pre_toks[idx - 1]))
        next_lat = idx + 1 < len(pre_toks) and bool(_LATIN_ALPHA_RE.search(pre_toks[idx + 1]))
        if bare in _SINGLE_HI_CONNECTOR and (prev_lat or next_lat):
            norm_toks.append(_SINGLE_HI_CONNECTOR[bare])
        else:
            norm_toks.append(tk)
    stitched = " ".join(norm_toks)
    if detect_script_language(stitched) == "en":
        return re.sub(r"\s+", " ", stitched).strip()

    # Split interleaved Devanagari vs ASCII spans so MarianMT translates ONLY pure-Devanagari grammar runs
    spans = re.split(r"([A-Za-z0-9][A-Za-z0-9\s\-,.:;!?()/&']*)", stitched)
    hi_indices = [i for i, sp in enumerate(spans) if sp and _DEVANAGARI_RE.search(sp)]
    if not hi_indices:
        return re.sub(r"\s+", " ", stitched).strip()

    tok, mod = _get_marian_hi_en()
    with torch.no_grad():
        for start in range(0, len(hi_indices), 8):
            batch_idxs = hi_indices[start : start + 8]
            batch_strs = [spans[idx].strip()[:max_chars_per_batch] for idx in batch_idxs]
            enc = tok(batch_strs, return_tensors="pt", padding=True, truncation=True, max_length=128)
            out_ids = mod.generate(**enc, max_new_tokens=96, num_beams=1, no_repeat_ngram_size=3)
            for idx, decoded in zip(batch_idxs, tok.batch_decode(out_ids, skip_special_tokens=True)):
                cleaned = re.sub(r"\s+", " ", decoded).strip()
                spans[idx] = f" {cleaned} " if cleaned else " "

    out = re.sub(r"\s+", " ", "".join(spans)).replace("।", ".").strip()
    return out or stitched


def translate_hi_to_en_batch(texts: list[str]) -> list[str]:
    """Translate multiple transcript blocks efficiently and preserve non-Hindi text unchanged."""
    return [translate_hi_to_en_text(t) if detect_script_language(t) != "en" else t for t in texts]
