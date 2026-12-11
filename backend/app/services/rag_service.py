"""Grounded RAG Study Assistant with stemmed hybrid retrieval, sequential slide continuation,
strict per-chunk relevance & claim verification, structured educational formatting, and abstention."""

from __future__ import annotations

from datetime import datetime, timezone
from difflib import SequenceMatcher
import re
from typing import Any

import numpy as np

from app.db.chroma_client import StudyMateVectorStore
from app.schemas.contracts import CitationRef, RAGAnswerResponse
from app.services.embedding_service import embed_texts
from app.services.model_loader import get_model_manager
from app.services.text_chunker import clean_extracted_text

ABSTAIN_MSG = "Relevant information not found in the uploaded resources."

_QUERY_STOPWORDS = {
    "what", "are", "the", "is", "for", "of", "in", "to", "a", "an", "how", "why",
    "when", "where", "which", "who", "does", "do", "did", "can", "could", "explain",
    "describe", "list", "summarize", "summary", "overview", "tell", "me", "about",
    "with", "on", "from", "by", "between", "and", "or", "vs", "versus",
    "differentiate", "difference", "differences", "compare", "comparison", "define",
    "definition", "give", "short", "note", "notes", "detail", "detailed", "briefly",
    "using", "its", "their", "without", "only", "exclude", "uploaded", "upload",
    "youtube", "video", "lecture", "recording", "transcript", "slide", "slides",
    "ppt", "ppts", "pdf", "pdfs", "document", "documents", "material", "materials",
    "source", "sources", "hindi", "english", "language", "please", "need", "want", "not",
}

_META_CLAUSE_RE = re.compile(
    r"\b(?:from\s+the\s+(?:youtube|video|lecture|uploaded|hindi|english)|"
    r"do\s+not\s+use\s+(?:ppts?|slides?|pdfs?)|using\s+only|explain\s+in\s+(?:english|hindi)|"
    r"based\s+on\s+the\s+(?:uploaded|selected))\b[^.?!]*",
    flags=re.IGNORECASE,
)

_DEFINITION_INTENT_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are)|define|definition\s+of|meaning\s+of|what\s+does\s+.+?\s+(?:mean|refer\s+to))\b",
    flags=re.IGNORECASE,
)

_SUMMARY_INTENT_RE = re.compile(
    r"\b(?:summarize|summary|overview|key\s+takeaways|recap|main\s+points)\b",
    flags=re.IGNORECASE,
)

_PROMO_NOISE_RE = re.compile(
    r"(?:please\s+(?:be\s+kind\s+enough\s+to\s+)?like(?:\s+(?:it|this\s+video))?|"
    r"comment\s+(?:any\s+of\s+)?your\s+doubts(?:\s+below)?|"
    r"comment\s+section|subscribe\s+to(?:\s+(?:our|the|this)\s+channel(?:\s+for\b[^.?!]*)?)?|"
    r"press\s+the\s+bell|happy\s+learning|meet\s+you\s+in\s+the\s+next\s+session|"
    r"more\s+videos\s+in\s+(?:our|my)\s+playlist|post\s+them\s+in\s+the\s+comment|"
    r"hope\s+(?:this|the)\s+session\s+was\s+informative)",
    flags=re.IGNORECASE,
)

_DOMAIN_UMBRELLA_WORDS = {
    "security", "cyber", "cybersecurity", "attack", "attacks", "system", "systems",
    "network", "networks", "information", "data", "concept", "concepts", "basics",
    "overview", "method", "methods", "technique", "techniques", "tool", "tools",
    "prevention", "prevent", "mitigation", "mitigate", "working", "role", "purpose", "importance",
}

_ACRONYM_MAP: dict[str, list[str]] = {
    "cia": ["confidentiality integrity availability"],
    "osint": ["open source intelligence"],
    "xss": ["cross site scripting", "cross-site scripting"],
    "csrf": ["cross site request forgery", "cross-site request forgery"],
    "sqli": ["sql injection"],
    "mitm": ["man in the middle", "man-in-the-middle"],
    "mfa": ["multi factor authentication", "multi-factor authentication"],
    "ids": ["intrusion detection system"],
    "ips": ["intrusion prevention system"],
    "dns": ["domain name system"],
    "arp": ["address resolution protocol"],
    "tcp": ["transmission control protocol"],
    "udp": ["user datagram protocol"],
    "nmap": ["network mapper"],
    "vapt": ["vulnerability assessment", "penetration testing"],
    "dfa": ["deterministic finite automata"],
}

_COMPARISON_RE = re.compile(
    r"\b(?:differentiate|difference|differences|compare|comparison|vs\.?|versus|distinguish)\b",
    flags=re.IGNORECASE,
)
_STEPS_RE = re.compile(
    r"\b(?:stages|steps|phases|lifecycle|life\s*cycle|workflow|process|chain)\b",
    flags=re.IGNORECASE,
)
_MULTI_ITEM_RE = re.compile(
    r"\b(?:what\s+are\s+(?:the|various|different)|list|four|three|two|five|seven|steps|stages|phases|conditions|types|categories|components|methods|properties|advantages|differences)\b",
    flags=re.IGNORECASE,
)


def _norm_stem(word: str) -> str:
    """Simple conservative inflection stemmer (plural/gerund/past) for academic term matching."""
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("es", "ed")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _content_terms(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) >= 2 and w not in _QUERY_STOPWORDS}


def _distinctive_terms(text: str) -> set[str]:
    base = _content_terms(text) - _DOMAIN_UMBRELLA_WORDS - {"type", "types", "stage", "stages", "step", "steps", "category", "categories"}
    return base if base else _content_terms(text)


def _expand_query_terms(question: str) -> tuple[str, set[str], list[str]]:
    q_terms = _content_terms(question)
    expanded_phrases: list[str] = []
    expanded_tokens: set[str] = set(q_terms)
    for tok in list(q_terms):
        if tok in _ACRONYM_MAP:
            for phr in _ACRONYM_MAP[tok]:
                expanded_phrases.append(phr)
                expanded_tokens.update(phr.split())
    aug_query = question if not expanded_phrases else f"{question} ({', '.join(expanded_phrases)})"
    return aug_query, expanded_tokens, expanded_phrases


def _tokenize_bm25(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+", text.lower())
    out: list[str] = []
    for tok in raw:
        out.append(tok)
        st = _norm_stem(tok)
        if st != tok:
            out.append(st)
    return out


def _sanitize_chunk(txt: str) -> str:
    safe, _ = clean_extracted_text(txt, sanitize_directives=True)
    safe = re.sub(r"\[FILTERED_DIRECTIVE\][^.\n]*\.?", "", safe).strip()
    # Filter noisy cover-art OCR lines inside [Diagram Text] blocks while keeping clean prose diagrams
    cleaned_lines: list[str] = []
    in_diagram = False
    for ln in safe.splitlines():
        st = ln.strip()
        if st.startswith("[Diagram Text]"):
            in_diagram = True
            continue
        if st.startswith("Transcript "):
            st = re.sub(
                r"^Transcript\s+\d{1,2}:\d{2}(?::\d{2})?(?:\s*-\s*\d{1,2}:\d{2}(?::\d{2})?)?[:\s-]*",
                "",
                st,
            ).strip()
            if not st:
                continue
            ln = st
        if in_diagram and st:
            toks = st.split()
            long_alpha = sum(1 for t in toks if re.match(r"^[A-Za-z]{4,}[.,:;!?']*$", t))
            if len(toks) >= 4 and (long_alpha / len(toks)) < 0.40:
                continue
        if _PROMO_NOISE_RE.search(st):
            st = _PROMO_NOISE_RE.sub("", st).strip()
            if len(st) < 12:
                continue
            cleaned_lines.append(st)
        else:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def _outro_promo_penalty(txt: str) -> float:
    low = txt.lower()
    hits = sum(
        1
        for kw in (
            "subscribe", "comment section", "like this", "bell icon",
            "next session", "happy learning", "playlist", "hope this session was informative",
        )
        if kw in low
    )
    if hits >= 2:
        return -0.35
    if hits == 1:
        return -0.15
    return 0.0


def _extract_comparison_targets(question: str) -> list[str]:
    m = re.search(r"(?:between|compare|vs\.?|versus)\s+(.+?)(?:\?|$)", question.strip(), flags=re.IGNORECASE)
    if not m:
        return []
    raw_tail = re.sub(r"\b(?:the|a|an|in|of)\b", " ", m.group(1), flags=re.IGNORECASE)
    parts = [re.sub(r"\s+", " ", p).strip(" ,.?") for p in re.split(r",|\band\b|\bvs\.?\b|\bversus\b", raw_tail, flags=re.IGNORECASE)]
    parts = [p for p in parts if len(p) >= 2]
    # Expand shorthand first item e.g. ["active", "passive reconnaissance"] -> ["active reconnaissance", "passive reconnaissance"]
    if len(parts) == 2 and len(parts[0].split()) == 1 and len(parts[1].split()) >= 2:
        parts[0] = f"{parts[0]} {' '.join(parts[1].split()[1:])}"
    return parts


def _term_match_stats(term_set: set[str], text: str) -> tuple[int, float]:
    if not term_set:
        return 0, 0.0
    txt_words = set(re.findall(r"[a-z0-9]+", text.lower()))
    txt_stems = {_norm_stem(w) for w in txt_words}
    hits = 0
    for t in term_set:
        st = _norm_stem(t)
        if t in txt_words or st in txt_stems:
            hits += 1
        elif len(t) >= 7 and any(abs(len(w) - len(t)) <= 2 and SequenceMatcher(None, t, w).ratio() >= 0.85 for w in txt_words):
            hits += 1
        elif t in _ACRONYM_MAP and any(all(w in txt_words for w in phr.split()) for phr in _ACRONYM_MAP[t]):
            hits += 1
    return hits, hits / len(term_set)


def _best_supporting_sentence(question: str, chunk_texts: list[str]) -> tuple[str, int]:
    _aug, exp_terms, _phrs = _expand_query_terms(question)
    if not exp_terms:
        return "", 0
    best_sent, best_score = "", (0, 0, 0)
    for txt in chunk_texts:
        safe = _sanitize_chunk(txt)
        flat = re.sub(r"(?<!\n)\n(?!\n)", " ", safe)
        for sent in re.split(r"(?<=[.!?])\s+|\n{2,}", flat):
            s = re.sub(r"\s+", " ", sent).strip()
            if len(s) < 15:
                continue
            hits, _ = _term_match_stats(exp_terms, s)
            score = (hits, 1 if s.endswith((".", "!", "?")) else 0, len(s))
            if score > best_score:
                best_sent, best_score = s, score
    return best_sent, best_score[0]


def _verify_claim_support(answer: str, chunk_text: str, question: str = "") -> bool:
    ans_toks = _content_terms(answer)
    if not ans_toks:
        return False
    ctx_stems = {_norm_stem(w) for w in re.findall(r"[a-z0-9]+", chunk_text.lower())}
    ans_stems = {_norm_stem(t) for t in ans_toks}
    shared = ans_stems & ctx_stems
    overlap = len(shared) / len(ans_stems)

    if len(ans_stems) <= 2 and len(_content_terms(question)) >= 2:
        q_dist = _distinctive_terms(question)
        q_hits, _ = _term_match_stats(q_dist, chunk_text)
        return q_hits >= 1 and len(shared) >= min(2, len(ans_stems))

    return (overlap >= 0.30 and len(shared) >= 2) or (len(shared) >= 4)


def _load_scoped_chunks(
    vector_store: StudyMateVectorStore,
    user_id: str,
    subject_id: str | None,
    document_ids: list[str] | None = None,
) -> tuple[list[str], list[str], list[dict]]:
    clauses: list[dict[str, Any]] = [{"user_id": user_id}]
    clean_docs = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    if clean_docs:
        if len(clean_docs) == 1:
            clauses.append({"doc_id": clean_docs[0]})
        else:
            clauses.append({"doc_id": {"$in": clean_docs}})
    elif subject_id:
        clauses.append({"subject_id": subject_id})

    where_filter: dict[str, Any] = clauses[0] if len(clauses) == 1 else {"$and": clauses}
    raw = vector_store.collection.get(where=where_filter, include=["documents", "metadatas"])
    return raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", [])


def _expand_adjacent_slide_chunks(
    top_hits: list[dict[str, Any]],
    pool_ids: list[str],
    pool_docs: list[str],
    pool_metas: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pull sequential slides (e.g. Slides 25-27 following Slide 24 Cyber Kill Chain, or Slides 20-21 following Slide 19 CIA Triad)."""
    if not top_hits or not pool_ids:
        return top_hits
    existing_ids = {h["id"] for h in top_hits}

    # Index pool by (doc_id, slide_number)
    by_doc_slide: dict[tuple[str, int], tuple[str, str, dict[str, Any]]] = {}
    for cid, doc_txt, meta in zip(pool_ids, pool_docs, pool_metas):
        m = re.match(r"Slide\s+(\d+)", str(meta.get("ref_label", "")))
        if m:
            by_doc_slide[(str(meta.get("doc_id", "")), int(m.group(1)))] = (cid, doc_txt, meta)

    added: list[dict[str, Any]] = []
    # Keep sequential continuation anchored around the top-1 primary chunk (avoid tangential slide leakage)
    anchors_for_seq = top_hits[:1]
    for anchor in anchors_for_seq:
        anchor_m = re.match(r"Slide\s+(\d+)", str(anchor["meta"].get("ref_label", "")))
        if not anchor_m:
            continue
        doc_id = str(anchor["meta"].get("doc_id", ""))
        s_num = int(anchor_m.group(1))
        anchor_head = anchor["text"].splitlines()[0].lower().strip() if anchor["text"] else ""
        anchor_low = anchor["text"].lower()
        is_multi_slide_intro = bool(
            re.search(r"\b(?:steps|stages|phases|consists of|A\.\s+[A-Z]|1\.\s+[A-Z])\b", anchor["text"])
        )
        if not is_multi_slide_intro and not anchor_head:
            continue

        for offset in (-1, 0, 1, 2, 3, 4):
            nxt = by_doc_slide.get((doc_id, s_num + offset))
            if not nxt:
                continue
            cid, txt, meta = nxt
            first_ln = next((ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("[")), "")
            same_title = bool(anchor_head and len(anchor_head) >= 5 and anchor_head[:12] in first_ln.lower())
            continues_seq = bool(re.match(r"^(?:\d+|[A-C])\.\s+[A-Z]", first_ln))
            is_prev_intro = offset == -1 and ("seven steps" in txt.lower() and "1." in anchor_low)
            if not (same_title or is_prev_intro or (is_multi_slide_intro and offset > 0 and continues_seq)):
                continue
            if cid in existing_ids:
                # Ensure already-retrieved sibling slides stay protected as sequential continuations
                for h in top_hits:
                    if h["id"] == cid:
                        h["sequential_continuation"] = True
                continue
            existing_ids.add(cid)
            added.append(
                {
                    "id": cid,
                    "dense": max(0.55, anchor["dense"] - 0.05 * abs(offset)),
                    "bm25": anchor["bm25"],
                    "dist_recall": anchor["dist_recall"],
                    "fused": anchor["fused"] - 0.02 * abs(offset),
                    "text": txt,
                    "meta": meta,
                    "sequential_continuation": True,
                }
            )

    return [*top_hits, *added]


def _trim_word_boundary(text: str, max_chars: int = 360) -> str:
    """Trim prose cleanly at a sentence or word boundary without cutting mid-word."""
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if len(t) <= max_chars:
        return t
    sub = t[:max_chars]
    last_dot = sub.rfind(".")
    if last_dot >= max_chars // 2:
        return sub[: last_dot + 1].strip()
    last_sp = sub.rfind(" ")
    if last_sp >= max_chars // 2:
        return sub[:last_sp].rstrip(",;:-") + "..."
    return sub.strip() + "..."


def _extract_focused_topic_sentences(
    question: str,
    relevant_chunks: list[tuple[dict[str, Any], str]],
    dist_terms: set[str],
    exp_dist: set[str],
    max_sentences: int = 5,
) -> list[tuple[str, str]]:
    """Extract clean, complete educational sentences actually defining or explaining the queried topic."""
    scored: list[tuple[tuple[int, int, int, int, float], str, str]] = []
    seen_s: set[str] = set()
    greeting_prefix_re = re.compile(
        r"^(?:(?:hello|hi|hey)\s+everyone[^.?!]*?(?=\b(?:today|we\s+will|what\s+(?:is|does)|in\s+this|so\s+))|"
        r"dear\s+students\s+welcome[^.?!]*?(?=\b(?:what\s+is|today|phishing|penetration)))",
        re.IGNORECASE,
    )

    for h, txt in relevant_chunks:
        ref = f"{h['meta'].get('source_filename', 'Document')}, {h['meta'].get('ref_label', '')}"
        dense = float(h.get("dense", 0.5))
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith("[")]
        if lines and len(lines[0].split()) <= 3 and "." not in lines[0] and ":" not in lines[0]:
            lines = lines[1:]
        joined = greeting_prefix_re.sub("", "\n".join(lines)).strip()
        # Split cleanly across both punctuation AND line breaks so multi-definition slides never bleed together
        raw_sents = re.split(r"(?<=[.!?])\s+|\n+", joined)
        expanded_sents: list[str] = []
        for rs in raw_sents:
            rs = rs.strip()
            if not rs:
                continue
            if len(rs.split()) > 38:
                sub_parts = re.split(
                    r"\s+(?=(?:so\s+what\s+(?:is|does|are)|so\s+in\s+simple\s+terms|"
                    r"so\s+(?:phishing|penetration)\s+\w+\s+(?:actually|in\s+simple)|"
                    r"(?:phishing\s+attack|penetration\s+testing)\s+(?:actually|it\s+actually|involves|is\s+the)|"
                    r"this\s+is\s+(?:what|called|known\s+as)|therefore|however|for\s+example|"
                    r"similarly|apart\s+from\s+this|now\s+let(?:'s|\s+us)|now\s+moving\s+on|moving\s+on\s+to|"
                    r"the\s+first\s+phase|in\s+this\s+(?:step|phase)|the\s+primary\s+purpose|"
                    r"on\s+the\s+other\s+hand|finally\s+in\s+conclusion)\b)",
                    rs,
                    flags=re.IGNORECASE,
                )
                expanded_sents.extend(p.strip() for p in sub_parts if len(p.strip()) >= 25)
            else:
                expanded_sents.append(rs)

        for raw_s in expanded_sents:
            s = raw_s.strip(" .;-")
            word_cnt = len(s.split())
            has_inline_def = (":" in s) or bool(re.search(r"\b(?:is|are|means|refers?\s+to)\b", s.lower()))
            if word_cnt < (4 if has_inline_def else 7) or _PROMO_NOISE_RE.search(s):
                continue
            low_s = s.lower()
            if any(
                g in low_s[:65]
                for g in (
                    "hello everyone",
                    "welcome to",
                    "welcome you all",
                    "dear students",
                    "curriculum of point",
                    "curriculum point",
                    "daily basis",
                    "news paper",
                )
            ):
                continue
            d_hits, _ = _term_match_stats(dist_terms or exp_dist, s)
            e_hits, _ = _term_match_stats(exp_dist, s)
            if e_hits == 0:
                continue
            # Strongly reward true definitional/explanatory clauses over casual mentions
            is_def = int(
                bool(
                    re.search(
                        r"\b(?:is\s+the\s+art\s+of|in\s+simple\s+terms|refers?\s+to|defined\s+as|involves?\s+sending|"
                        r"mimic\s+legitimate|reveal\s+sensitive|finding\s+vulnerabilities|is\s+a\s+(?:process|type|technique|method|attack)|"
                        r"broken\s+down\s+into|primary\s+purpose|phases|aims?\s+(?:at|to))\b",
                        low_s,
                    )
                )
            )
            has_filler = int(
                bool(re.search(r"\b(?:guys|hope\s+now|let\s+me\s+walk|agenda|i'm\s+archana)\b", low_s))
            )
            is_list_dump = int(s.count(";") >= 3 or len(s.split()) > 95)
            norm = re.sub(r"\W+", "", low_s)[:50]
            if norm in seen_s:
                continue
            seen_s.add(norm)
            clean_out = _trim_word_boundary(s, max_chars=360)
            if clean_out and clean_out[0].islower():
                clean_out = clean_out[0].upper() + clean_out[1:]
            if not clean_out.endswith((".", "!", "?")):
                clean_out += "."
            scored.append(((d_hits, is_def, -has_filler, -is_list_dump, dense), clean_out, ref))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(s, ref) for _, s, ref in scored[:max_sentences]]


def _synthesize_structured_educational_answer(
    question: str,
    ranked_hits: list[dict[str, Any]],
) -> str | None:
    """Build clean, verified structured markdown strictly from relevant non-promo educational chunks."""
    if not ranked_hits:
        return None
    sanitized_chunks = [_sanitize_chunk(h["text"]) for h in ranked_hits]

    is_summary_req = bool(_SUMMARY_INTENT_RE.search(question))
    is_def_req = bool(_DEFINITION_INTENT_RE.search(question)) and not bool(_MULTI_ITEM_RE.search(question)) and not bool(_STEPS_RE.search(question))

    # Case 0: Lecture / Document Summary intent across beginning, middle, and key takeaways (never outro promo)
    if is_summary_req:
        pts: list[str] = []
        seen_n: set[str] = set()
        for h, txt in zip(ranked_hits[:8], sanitized_chunks[:8]):
            if _outro_promo_penalty(txt) < -0.2:
                continue
            ref = f"{h['meta'].get('source_filename', 'Document')}, {h['meta'].get('ref_label', '')}"
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith("[")]
            flat = " ".join(lines)
            first_sent = next((s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if len(s.strip()) > 25 and not _PROMO_NOISE_RE.search(s)), "")
            if first_sent:
                norm = re.sub(r"\W+", "", first_sent.lower())[:45]
                if norm not in seen_n:
                    seen_n.add(norm)
                    pts.append(f"- {first_sent[:240].rstrip('.')} *({ref})*")
        if pts:
            return "### Key Takeaways & Summary\n\n" + "\n".join(pts[:7])

    # Case 1: Comparison / Differences ("Differentiate between X and Y")
    comp_targets = _extract_comparison_targets(question)
    if _COMPARISON_RE.search(question) and len(comp_targets) >= 2:
        sections: list[str] = []
        matched_targets = 0
        used_chunk_indices: set[int] = set()

        for tgt in comp_targets:
            t_terms = _content_terms(tgt)
            if not t_terms:
                continue

            # Rank candidate chunks for this target: dedicated heading match > multi-target joint slide clause > incidental mention
            cand_matches: list[tuple[int, int, str]] = []
            for idx, txt in enumerate(sanitized_chunks):
                src = f"{ranked_hits[idx]['meta'].get('source_filename', 'Notes')}, {ranked_hits[idx]['meta'].get('ref_label', '')}"
                lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                head_rec = max((_term_match_stats(t_terms, ln)[1] for ln in lines[:2]), default=0.0)
                joint_targets_in_head = sum(1 for ot in comp_targets if _term_match_stats(_content_terms(ot), lines[0])[1] >= 0.7) if lines else 0

                # Clause-level extraction for sentences like "A vulnerability is X, a threat is Y, and risk is Z"
                clauses: list[str] = []
                for ln in lines:
                    if ln.startswith("["):
                        continue
                    for sent in re.split(r"(?<=[.!?])\s+", ln):
                        for cl in re.split(r",\s+(?:and\s+)?|\band\s+(?=(?:a\s+|an\s+|the\s+)?[a-z]+\s+(?:is|refers)\b)", sent):
                            cl_s = cl.strip(" .,")
                            if len(cl_s) > 12:
                                clauses.append(cl_s)

                hit_lines = [ln for ln in lines if not ln.startswith("[") and _term_match_stats(t_terms, ln)[1] >= 0.75]
                hit_clauses = [c for c in clauses if _term_match_stats(t_terms, c)[1] >= 0.75]

                if hit_lines or hit_clauses:
                    is_table_row = any(";" in hl and _term_match_stats(t_terms, hl.split(";")[0])[1] >= 0.75 for hl in hit_lines)
                    is_unlike = bool(hit_lines) and hit_lines[0].lower().startswith("unlike ")
                    summary = ""
                    if is_table_row:
                        tr = next(hl for hl in hit_lines if ";" in hl and _term_match_stats(t_terms, hl.split(";")[0])[1] >= 0.75)
                        summary = f"{tr} *({src})*"
                        score = 4
                    elif joint_targets_in_head >= 2 and hit_clauses:
                        best_cl = next((c for c in hit_clauses if " is " in c.lower() or " refers " in c.lower()), hit_clauses[0])
                        summary = f"{best_cl}. *({src})*"
                        score = 6
                    elif head_rec >= 0.80 and idx not in used_chunk_indices:
                        pts = [ln for ln in lines[1:6] if not ln.startswith("[") and not ln.startswith("Unlike ")]
                        body = " ".join(pts) if pts else (hit_clauses[0] if hit_clauses else hit_lines[0])
                        summary = f"{body} *({src})*"
                        exact_head_only = lines and _term_match_stats(t_terms, lines[0])[1] >= 0.80 and len(lines[0].split()) <= len(t_terms) + 1
                        score = (6 if exact_head_only else 5) if not is_unlike else 2
                    elif head_rec >= 0.80:
                        pts = [ln for ln in lines[1:5] if not ln.startswith("[")]
                        summary = f"{' '.join(pts) if pts else hit_lines[0]} *({src})*"
                        score = 4
                    else:
                        chosen = hit_clauses[0] if hit_clauses else hit_lines[0]
                        summary = f"{chosen} *({src})*"
                        score = 1 if is_unlike else (3 if idx not in used_chunk_indices else 0)
                    cand_matches.append((score, idx, summary))

            if cand_matches:
                cand_matches.sort(key=lambda x: x[0], reverse=True)
                best_sc, best_idx, best_sum = cand_matches[0]
                if best_sc > 0 or not used_chunk_indices:
                    used_chunk_indices.add(best_idx)
                    matched_targets += 1
                    sections.append(f"- **{tgt.title()}**: {best_sum}")

        if matched_targets >= 2:
            return f"### Comparison: {', '.join(t.title() for t in comp_targets)}\n\n" + "\n".join(sections)

    # Filter chunks strictly to those ACTUALLY relevant to the question (or sequential continuations of #1 anchor)
    dist_terms = _distinctive_terms(question)
    _, exp_dist, _ = _expand_query_terms(" ".join(dist_terms))
    anchor_doc_id = str(ranked_hits[0]["meta"].get("doc_id", ""))
    titled_matches: list[tuple[dict[str, Any], str]] = []
    relevant_chunks: list[tuple[dict[str, Any], str]] = []
    for h, txt in zip(ranked_hits, sanitized_chunks):
        first_ln = txt.splitlines()[0] if txt else ""
        _, title_rec = _term_match_stats(dist_terms or exp_dist, first_ln)
        q_hits, q_rec = _term_match_stats(exp_dist, txt)
        if h.get("sequential_continuation"):
            relevant_chunks.append((h, txt))
            titled_matches.append((h, txt))
        elif title_rec >= 0.50 or (q_hits >= 1 and q_rec >= 0.45):
            relevant_chunks.append((h, txt))
            if title_rec >= 0.50 or (dist_terms and _term_match_stats(dist_terms, txt)[1] >= 0.50):
                titled_matches.append((h, txt))

    if titled_matches:
        # Prefer sequential/primary doc cluster when it covers all query distinctive terms cleanly
        primary_doc = str(titled_matches[0][0]["meta"].get("doc_id", ""))
        same_doc_cluster = [(h, t) for h, t in titled_matches if str(h["meta"].get("doc_id", "")) == primary_doc]
        combined_same = "\n".join(t for _, t in same_doc_cluster)
        if same_doc_cluster and dist_terms and _term_match_stats(dist_terms, combined_same)[1] >= 0.85:
            relevant_chunks = same_doc_cluster
        else:
            relevant_chunks = titled_matches
    elif not relevant_chunks:
        relevant_chunks = [(ranked_hits[0], sanitized_chunks[0])]

    # When top hits belong to the same presentation, keep slides near the highest-ranked anchor intact & sorted chronologically
    anchor_slide_m = re.search(r"Slide\s+(\d+)", str(relevant_chunks[0][0]["meta"].get("ref_label", ""))) if relevant_chunks else None
    if anchor_slide_m and len(relevant_chunks) > 1:
        anchor_doc = relevant_chunks[0][0]["meta"].get("doc_id")
        anchor_num = int(anchor_slide_m.group(1))
        contiguous = [
            (h, t)
            for h, t in relevant_chunks
            if h["meta"].get("doc_id") == anchor_doc
            and re.search(r"Slide\s+(\d+)", str(h["meta"].get("ref_label", "")))
            and abs(int(re.search(r"Slide\s+(\d+)", str(h["meta"].get("ref_label", ""))).group(1)) - anchor_num) <= 4
        ]
        if len(contiguous) >= 2:
            relevant_chunks = contiguous

    same_doc_slides = len({h["meta"].get("doc_id") for h, _ in relevant_chunks}) == 1 and all(
        re.search(r"Slide\s+\d+", str(h["meta"].get("ref_label", ""))) for h, _ in relevant_chunks
    )
    if same_doc_slides:
        relevant_chunks.sort(
            key=lambda x: int(re.search(r"Slide\s+(\d+)", str(x[0]["meta"].get("ref_label", "0"))).group(1))
        )

    # Strict Definition Intent Guard: for "What is X?" / "Define X", extract ONLY X-defining sentences/clauses
    # (never dump unrelated multi-item cybercrime tables or raw closing transcript monologues!)
    if is_def_req:
        focused = _extract_focused_topic_sentences(question, relevant_chunks, dist_terms, exp_dist, max_sentences=4)
        if focused:
            if len(focused) == 1:
                return f"{focused[0][0]} *({focused[0][1]})*"
            lead_s, lead_ref = focused[0]
            more = "\n".join(f"- {s} *({rf})*" for s, rf in focused[1:])
            return f"{lead_s} *({lead_ref})*\n\n{more}"

    # Case 2: Table-rich conceptual slides (only when plural/list/types/table/comparison, NOT single definition!)
    table_chunks = [(h, txt) for h, txt in relevant_chunks if "[Table]" in txt]
    if not is_def_req and table_chunks and (_MULTI_ITEM_RE.search(question) or "type" in question.lower() or "table" in question.lower() or "tool" in question.lower()):
        rows_out: list[str] = []
        seen_r: set[str] = set()
        for h, txt in table_chunks[:2]:
            ref = f"{h['meta'].get('source_filename', 'Document')}, {h['meta'].get('ref_label', '')}"
            for ln in txt.splitlines():
                if ";" in ln and ":" in ln:
                    norm = re.sub(r"\W+", "", ln.lower())[:50]
                    if norm not in seen_r:
                        seen_r.add(norm)
                        rows_out.append(f"- {ln.strip()} *({ref})*")
        if rows_out:
            return "\n".join(rows_out[:12])

    # Case 3: Multi-step sequences / Multi-slide frameworks (CIA Triad, Cyber Kill Chain, PenTest Lifecycle)
    is_spoken_pool = any(
        str(h["meta"].get("doc_format", "")) in {"youtube", "audio", "video", "transcript"}
        for h, _ in relevant_chunks[:3]
    )
    if not is_def_req and (len(relevant_chunks) >= 2 or _STEPS_RE.search(question) or "cia" in dist_terms or _MULTI_ITEM_RE.search(question)):
        bullets: list[str] = []
        seen_norm: set[str] = set()
        intro_line = ""

        for h, txt in relevant_chunks[:6]:
            ref = f"{h['meta'].get('source_filename', 'Document')}, {h['meta'].get('ref_label', '')}"
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.startswith("[")]
            if not lines:
                continue

            step_indices = [i for i, ln in enumerate(lines) if re.match(r"^(?:\d+|[A-C])\.\s+[A-Z]", ln)]
            if step_indices:
                if not intro_line and step_indices[0] > 0:
                    pre = " ".join(ln for ln in lines[: step_indices[0]] if len(ln) > 15 and not ln.endswith(":"))
                    if pre and "consists of" not in pre.lower():
                        intro_line = pre
                for si_idx, start_i in enumerate(step_indices):
                    end_i = step_indices[si_idx + 1] if si_idx + 1 < len(step_indices) else len(lines)
                    seg = lines[start_i:end_i]
                    heading = seg[0].rstrip(":")
                    details: list[str] = []
                    cur_lbl = ""
                    for sub in seg[1:]:
                        if sub in {"Goal", "Methods", "Example", "Definition", "Purpose"}:
                            cur_lbl = sub
                        elif cur_lbl:
                            if cur_lbl == "Methods" and sum(1 for d in details if ":" not in d) < 3:
                                details.append(sub)
                            elif cur_lbl in {"Goal", "Example"}:
                                details.append(f"{cur_lbl}: {sub}")
                                cur_lbl = ""
                        else:
                            details.append(sub)
                    line_str = f"- **{heading}**" + (f" — {'; '.join(details[:5])}" if details else "") + f" *({ref})*"
                    norm = re.sub(r"\W+", "", heading.lower())[:40]
                    if norm not in seen_norm:
                        seen_norm.add(norm)
                        bullets.append(line_str)
            elif not is_spoken_pool:
                flat = " ".join(lines)
                if not intro_line and len(relevant_chunks) > 1:
                    intro_line = _trim_word_boundary(flat, max_chars=320) + f" *({ref})*"
                else:
                    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if not _PROMO_NOISE_RE.search(s)][:3]
                    concise = _trim_word_boundary(" ".join(sents), max_chars=300)
                    norm = re.sub(r"\W+", "", concise.lower())[:50]
                    if len(concise) > 20 and norm not in seen_norm:
                        seen_norm.add(norm)
                        bullets.append(f"- {concise} *({ref})*")

        if bullets:
            header = intro_line + "\n\n" if intro_line else ""
            return f"{header}" + "\n".join(bullets[:12])
        if intro_line:
            return intro_line

    # Case 4: Spoken transcript or prose explanation — always synthesize clean educational points rather than raw transcript dump
    focused_exp = _extract_focused_topic_sentences(question, relevant_chunks, dist_terms, exp_dist, max_sentences=5)
    if focused_exp:
        if len(focused_exp) == 1:
            return f"{focused_exp[0][0]} *({focused_exp[0][1]})*"
        lead_s, lead_ref = focused_exp[0]
        bullets_exp = "\n".join(f"- {s} *({rf})*" for s, rf in focused_exp[1:])
        return f"{lead_s} *({lead_ref})*\n\n{bullets_exp}"

    h0, txt0 = relevant_chunks[0]
    ref0 = f"{h0['meta'].get('source_filename', 'Document')}, {h0['meta'].get('ref_label', '')}"
    clean_lines = [ln.strip() for ln in txt0.splitlines() if ln.strip() and not ln.startswith("[")]
    if len(clean_lines) >= 2 and clean_lines[0].endswith(":"):
        clean_lines = clean_lines[1:]
    full_para = " ".join(clean_lines)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", full_para) if len(s.strip()) > 15 and not _PROMO_NOISE_RE.search(s)]
    if sents:
        return " ".join(sents[:4]) + f" *({ref0})*"
    return None


def _run_flant5_qa(question: str, context_blocks: list[str], top_sanitized: list[str], max_dense: float) -> str:
    """Run fine-tuned flan-t5-small rag_qa LoRA (with base-model fallback on over-abstention)."""
    import torch

    prompt = (
        f"Answer strictly from context. If insufficient, reply '{ABSTAIN_MSG}' "
        f"Question: {question} Context: {' '.join(context_blocks)}"
    )
    with get_model_manager().use_flant5(adapter_name="rag_qa") as (tok, model):
        enc = tok(prompt, truncation=True, max_length=512, return_tensors="pt")
        with torch.no_grad():
            out_ids = model.generate(**enc, max_new_tokens=160, num_beams=2, no_repeat_ngram_size=3)
        pred = tok.decode(out_ids[0], skip_special_tokens=True).strip()

        low_pred = pred.lower()
        q_terms = _content_terms(question)
        _, best_hits = _best_supporting_sentence(question, top_sanitized)
        strong_overlap = max_dense >= 0.42 and best_hits >= min(2, max(1, len(q_terms)))

        if (not pred or "not found" in low_pred or "insufficient" in low_pred) and strong_overlap:
            base_prompt = (
                "Explain based strictly on the context. If the answer is not in the context, say unanswerable.\n"
                f"Question: {question}\nContext: {' '.join(context_blocks)}"
            )
            base_enc = tok(base_prompt, truncation=True, max_length=512, return_tensors="pt")
            with model.disable_adapter(), torch.no_grad():
                base_ids = model.generate(**base_enc, max_new_tokens=160, num_beams=2, no_repeat_ngram_size=3)
            base_pred = tok.decode(base_ids[0], skip_special_tokens=True).strip()
            if base_pred and "unanswerable" not in base_pred.lower() and "not found" not in base_pred.lower():
                pred = base_pred
    return pred


def answer_grounded_question(
    vector_store: StudyMateVectorStore,
    user_id: str,
    question: str,
    subject_id: str | None = None,
    document_ids: list[str] | None = None,
    top_k: int = 5,
    tau_retrieval: float = 0.50,
    allow_structured_synthesis: bool = True,
) -> RAGAnswerResponse:
    """Retrieve user-isolated chunks (strictly honoring subject_id & document_ids), rerank cleanly, and verify citations."""
    now = datetime.now(timezone.utc)
    cleaned_q, _ = clean_extracted_text(question)
    if not cleaned_q:
        return RAGAnswerResponse(answer=ABSTAIN_MSG, abstained=True, citations=[], retrieval_max_score=0.0, timestamp=now)

    # Cross-lingual normalization if student queries in Hindi/Hinglish Devanagari
    from app.services.multilingual_service import detect_script_language, translate_hi_to_en_text

    if detect_script_language(cleaned_q) in {"hi", "hi-en"}:
        cleaned_q = translate_hi_to_en_text(cleaned_q)

    topic_query = _META_CLAUSE_RE.sub(" ", cleaned_q)
    topic_query = re.sub(r"\s+", " ", topic_query).strip() or cleaned_q

    aug_query, _exp_q_terms, _ = _expand_query_terms(topic_query)
    dist_q_terms = _distinctive_terms(topic_query)
    exp_dist_terms = set(dist_q_terms)
    for t in list(dist_q_terms):
        if t in _ACRONYM_MAP:
            for phr in _ACRONYM_MAP[t]:
                exp_dist_terms.update(phr.split())

    clean_doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    q_emb = embed_texts([aug_query])[0]
    dense_res = vector_store.query_user_chunks(
        user_id=user_id,
        query_embedding=q_emb,
        n_results=max(top_k * 3, 18),
        subject_id=subject_id,
        document_ids=clean_doc_ids or None,
    )

    ids = dense_res.get("ids", [[]])[0]
    dists = dense_res.get("distances", [[]])[0]
    docs = dense_res.get("documents", [[]])[0]
    metas = dense_res.get("metadatas", [[]])[0]

    if not ids:
        return RAGAnswerResponse(answer=ABSTAIN_MSG, abstained=True, citations=[], retrieval_max_score=0.0, timestamp=now)

    dense_by_id: dict[str, tuple[float, str, dict]] = {}
    for cid, d, txt, meta in zip(ids, dists, docs, metas):
        dense_by_id[cid] = (max(0.0, min(1.0, 1.0 - float(d))), txt, meta)

    scoped_ids, scoped_docs, scoped_metas = _load_scoped_chunks(
        vector_store, user_id, subject_id, document_ids=clean_doc_ids or None
    )
    if scoped_ids and len(scoped_ids) <= 600:
        pool_ids, pool_docs, pool_metas = list(scoped_ids), list(scoped_docs), list(scoped_metas)
    else:
        pool_ids, pool_docs, pool_metas = list(ids), list(docs), list(metas)

    from rank_bm25 import BM25Okapi

    tokenized_corpus = [_tokenize_bm25(doc) for doc in pool_docs]
    bm25_q_toks = _tokenize_bm25(aug_query)
    bm25_scores = BM25Okapi(tokenized_corpus).get_scores(bm25_q_toks) if any(tokenized_corpus) else np.zeros(len(pool_docs))
    max_bm25 = float(np.max(bm25_scores)) if len(bm25_scores) else 0.0
    norm_bm25 = (bm25_scores / max_bm25) if max_bm25 > 0 else np.zeros(len(pool_docs))

    # Build fused candidate ranking across dense top + high-BM25, strongly penalizing YouTube outro/CTA chunks
    ranked: list[dict[str, Any]] = []
    missing_dense_indices: list[int] = []
    for idx, (cid, b_sim, doc_txt, meta) in enumerate(zip(pool_ids, norm_bm25, pool_docs, pool_metas)):
        hits, dist_rec = _term_match_stats(exp_dist_terms, doc_txt)
        if cid in dense_by_id:
            d_sim = dense_by_id[cid][0]
        elif float(b_sim) >= 0.30 or dist_rec >= 0.50:
            missing_dense_indices.append(idx)
            d_sim = 0.45
        else:
            continue
        title_str = next((ln for ln in doc_txt.splitlines() if ln.strip() and not ln.strip().startswith("[")), "")
        _, title_rec = _term_match_stats(exp_dist_terms, title_str)
        is_cover_only = ("chapter one" in doc_txt.lower() or "introduction to" in doc_txt.lower()[:80]) and len(doc_txt) < 160
        cover_penalty = -0.18 if is_cover_only else 0.0
        promo_penalty = _outro_promo_penalty(doc_txt)
        # Reward definitional lecture chunks vs tangential closing mentions
        def_bonus = 0.05 if (hits >= 1 and re.search(r"\b(?:refers to|defined as|in simple terms|is the art of)\b", doc_txt.lower())) else 0.0
        fused = 0.56 * d_sim + 0.20 * float(b_sim) + 0.16 * dist_rec + 0.08 * title_rec + cover_penalty + promo_penalty + def_bonus
        ranked.append(
            {
                "id": cid,
                "dense": d_sim,
                "bm25": float(b_sim),
                "dist_recall": dist_rec,
                "dist_hits": hits,
                "fused": fused,
                "text": doc_txt,
                "meta": meta,
            }
        )

    if missing_dense_indices:
        extra_texts = [pool_docs[i] for i in missing_dense_indices]
        extra_embs = embed_texts(extra_texts)
        q_vec = np.array(q_emb)
        emb_by_cid = {pool_ids[i]: float(np.array(ev) @ q_vec) for i, ev in zip(missing_dense_indices, extra_embs)}
        for r in ranked:
            if r["id"] in emb_by_cid:
                d_sim = max(0.0, min(1.0, emb_by_cid[r["id"]]))
                r["dense"] = d_sim
                title_str = next((ln for ln in r["text"].splitlines() if ln.strip() and not ln.strip().startswith("[")), "")
                _, title_rec = _term_match_stats(exp_dist_terms, title_str)
                r["fused"] = 0.56 * d_sim + 0.20 * r["bm25"] + 0.16 * r["dist_recall"] + 0.08 * title_rec

    ranked.sort(key=lambda r: r["fused"], reverse=True)
    # Guarantee top dense matches are preserved alongside top fused hybrid matches
    top_dense_only = sorted(ranked, key=lambda r: r["dense"], reverse=True)[:3]
    top_hits = list(ranked[: max(top_k, 6)])
    seen_top_ids = {h["id"] for h in top_hits}
    for td in top_dense_only:
        if td["id"] not in seen_top_ids:
            top_hits.append(td)
            seen_top_ids.add(td["id"])
    max_dense = max((h["dense"] for h in top_hits), default=0.0)
    best_single_rec = max((h["dist_recall"] for h in top_hits), default=0.0)
    best_single_hits = max((h["dist_hits"] for h in top_hits), default=0)

    # Reject bare list-only mentions (e.g. "Examples:\nSQL Injection") when no chunk actually explains the topic
    core_hits_explanatory = False
    for h in top_hits:
        hits_h, rec_h = _term_match_stats(exp_dist_terms, h["text"])
        if not (rec_h >= 0.50 or (h["dense"] >= 0.72 and hits_h >= (1 if len(exp_dist_terms) <= 2 else 2))):
            continue
        clean_t = _sanitize_chunk(h["text"])
        lines_t = [ln.strip() for ln in clean_t.splitlines() if ln.strip() and not ln.strip().startswith("[")]
        for idx_l, ln_t in enumerate(lines_t):
            l_hits, _ = _term_match_stats(exp_dist_terms, ln_t)
            if l_hits == 0:
                continue
            words_l = ln_t.split()
            # Full explanatory sentence, table row, or heading introducing its own paragraph
            if len(words_l) >= 6 or ";" in ln_t:
                core_hits_explanatory = True
                break
            # Multi-line section header (e.g. "CIA Triad" followed by its definition, NOT an "Examples" sub-bullet)
            prev_l = lines_t[idx_l - 1].lower() if idx_l > 0 else ""
            in_examples_list = any(
                lines_t[k].lower().rstrip(":") in {"examples", "example", "tools"}
                for k in range(max(0, idx_l - 6), idx_l)
            )
            if not in_examples_list and idx_l + 1 < len(lines_t) and len(lines_t[idx_l + 1].split()) >= 5 and ":" not in prev_l:
                core_hits_explanatory = True
                break
        if core_hits_explanatory:
            break

    has_relevant_evidence = core_hits_explanatory and (
        (best_single_rec >= 0.50 and max_dense >= 0.36)
        or (max_dense >= 0.72 and best_single_hits >= (1 if len(exp_dist_terms) <= 2 else 2))
    )

    if (max_dense < tau_retrieval and best_single_rec < 0.50) or (not has_relevant_evidence and not _SUMMARY_INTENT_RE.search(cleaned_q)):
        return RAGAnswerResponse(
            answer=ABSTAIN_MSG,
            abstained=True,
            citations=[],
            retrieval_max_score=round(max_dense, 4),
            timestamp=now,
        )

    # Expand adjacent slide sequence ONLY after relevance is verified (e.g. Slides 24 -> 25,26,27; Slide 19 -> 20,21)
    expanded_hits = _expand_adjacent_slide_chunks(top_hits, pool_ids, pool_docs, pool_metas)

    context_blocks: list[str] = []
    top_sanitized: list[str] = []
    for hit in expanded_hits[:5]:
        safe_txt = _sanitize_chunk(hit["text"])
        if not safe_txt:
            continue
        top_sanitized.append(safe_txt)
        fname = hit["meta"].get("source_filename", "Document")
        ref_lbl = hit["meta"].get("ref_label", "p. 1")
        context_blocks.append(f"[{fname}, {ref_lbl}] {safe_txt[:700]}")

    t5_pred = _run_flant5_qa(topic_query, context_blocks, top_sanitized, max_dense) if context_blocks else ""
    low_t5 = t5_pred.lower()
    t5_abstained = not t5_pred or "not found" in low_t5 or "insufficient" in low_t5 or "unanswerable" in low_t5

    # Determine when structured multi-chunk/complete synthesis is required over short-span 77M flan-t5 extraction
    anchor_words = len(expanded_hits[0]["text"].split()) if expanded_hits else 0
    is_spoken_src = any(str(h["meta"].get("doc_format", "")) in {"youtube", "audio", "video", "transcript"} for h in expanded_hits[:3])
    is_def_query = bool(_DEFINITION_INTENT_RE.search(topic_query)) and not bool(_MULTI_ITEM_RE.search(topic_query))
    t5_noisy_or_multi_dump = (
        "document body" in low_t5
        or t5_pred.count(":") >= 2
        or t5_pred.strip().startswith("-")
    )
    needs_rich_answer = (
        t5_abstained
        or is_spoken_src
        or bool(_SUMMARY_INTENT_RE.search(cleaned_q))
        or len(t5_pred.split()) < 10
        or (is_def_query and (t5_noisy_or_multi_dump or len(t5_pred.split()) < 15))
        or bool(_COMPARISON_RE.search(cleaned_q))
        or bool(_STEPS_RE.search(cleaned_q))
        or bool(_MULTI_ITEM_RE.search(cleaned_q))
        or "cia" in dist_q_terms
        or (len(dist_q_terms) >= 2 and topic_query.lower().startswith(("explain", "describe")))
        or (topic_query.lower().startswith(("what is", "explain", "describe", "define")) and len(t5_pred.split()) < min(35, anchor_words // 2))
    )

    synthesis_pool = _expand_adjacent_slide_chunks(ranked[:10], pool_ids, pool_docs, pool_metas) if _COMPARISON_RE.search(cleaned_q) else expanded_hits

    final_answer = t5_pred
    if allow_structured_synthesis and needs_rich_answer:
        structured = _synthesize_structured_educational_answer(topic_query, synthesis_pool)
        if structured:
            final_answer = structured

    low_final = final_answer.lower()
    if not final_answer or "not found" in low_final or "insufficient" in low_final or "unanswerable" in low_final:
        return RAGAnswerResponse(
            answer=ABSTAIN_MSG,
            abstained=True,
            citations=[],
            retrieval_max_score=round(max_dense, 4),
            timestamp=now,
        )

    citations: list[CitationRef] = []
    seen_cit_keys: set[tuple[str, str]] = set()
    for hit in expanded_hits:
        if _verify_claim_support(final_answer, hit["text"], question=cleaned_q):
            meta = hit["meta"]
            did = str(meta.get("doc_id", ""))
            rlbl = str(meta.get("ref_label", "p. 1"))
            if (did, rlbl) in seen_cit_keys:
                continue
            seen_cit_keys.add((did, rlbl))
            src_url = meta.get("source_url")
            s_sec = meta.get("start_sec")
            e_sec = meta.get("end_sec")
            p_num = meta.get("page_number")
            d_fmt = str(meta.get("doc_format", "pdf"))
            ts_link = None
            if src_url and s_sec is not None:
                sep = "&" if "?" in str(src_url) else "?"
                ts_link = f"{src_url}{sep}t={max(0, int(float(s_sec)))}s"
            citations.append(
                CitationRef(
                    doc_id=did,
                    source_filename=str(meta.get("source_filename", "Unknown")),
                    doc_format=d_fmt,  # type: ignore[arg-type]
                    reference_label=rlbl,
                    snippet=_sanitize_chunk(hit["text"])[:240],
                    verified=True,
                    page_number=int(p_num) if p_num is not None else None,
                    source_url=str(src_url) if src_url else None,
                    start_sec=float(s_sec) if s_sec is not None else None,
                    end_sec=float(e_sec) if e_sec is not None else None,
                    timestamp_link=ts_link,
                    source_modality=str(meta.get("source_modality")) if meta.get("source_modality") else None,
                )
            )

    if not citations:
        return RAGAnswerResponse(
            answer=ABSTAIN_MSG,
            abstained=True,
            citations=[],
            retrieval_max_score=round(max_dense, 4),
            timestamp=now,
        )

    return RAGAnswerResponse(
        answer=final_answer,
        abstained=False,
        ai_generated=True,
        citations=citations,
        retrieval_max_score=round(max_dense, 4),
        timestamp=now,
    )
