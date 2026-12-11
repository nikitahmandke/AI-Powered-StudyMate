"""Grounded Educational Quiz Generation service with FLAN-T5 quiz_gen LoRA,
in-corpus contrastive distractors, multi-format question synthesis, and strict quality validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import json
import random
import re
from typing import Any

from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import Document, DocumentChunk, Quiz, QuizQuestion, Syllabus, SyllabusTopic, TopicMapping
from app.services.embedding_service import build_chunk_ref_label, embed_texts
from app.services.model_loader import get_model_manager
from app.services.text_chunker import clean_extracted_text

_SLIDE_ARTIFACT_RE = re.compile(
    r"(?:\bSlide\s+\d+|\bUploaded Study Material\b|\bChapter\s+(?:One|Two|Three|Four|Five|\d+)|"
    r"^\d+\.\d+\s+[A-Z]|\bThank\s*you\b|\[Diagram Text\]|\[Table\]|\[Chapter Outline\]|"
    r"\bintroduction to computer\b|\bsome-ethical\b)",
    flags=re.IGNORECASE,
)
_REPEAT_WORD_RE = re.compile(r"\b([a-z]{2,}(?:\s+[a-z]{2,}){0,2})\s+\1\b", flags=re.IGNORECASE)
_BAD_ANSWER_TOKENS = {
    "system", "organization", "thing", "concept", "material", "slide", "chapter",
    "unit", "section", "example", "various", "information", "process", "method",
    "the only difference", "the goal", "difference", "goal", "purpose",
}
_GENERIC_BOILERPLATE_OPT = re.compile(
    r"(?:completely eliminates resource allocation|unrelated to this unit|none of the mechanisms)",
    flags=re.IGNORECASE,
)


@dataclass
class GeneratedQuizSummary:
    quiz_id: str
    topic_id: str | None
    difficulty: str
    quiz_type: str
    question_count: int
    fallback_used_count: int
    warning_message: str | None = None
    questions: list[dict[str, Any]] = field(default_factory=list)


def _norm_option(opt: str) -> str:
    s = re.sub(r"^(?:the|a|an)\s+", "", opt.strip().lower())
    return re.sub(r"\s+", " ", s)


def _is_near_duplicate(cand: str, existing: list[str], thresh: float = 0.80) -> bool:
    nc = _norm_option(cand)
    if not nc:
        return True
    cand_toks = {w for w in re.findall(r"[a-z0-9]+", nc) if len(w) > 2}
    for ex in existing:
        ne = _norm_option(ex)
        if not ne:
            continue
        if nc == ne or (len(nc) >= 5 and len(ne) >= 5 and (nc in ne or ne in nc)):
            return True
        if SequenceMatcher(None, nc, ne).ratio() >= thresh:
            return True
        ex_toks = {w for w in re.findall(r"[a-z0-9]+", ne) if len(w) > 2}
        if cand_toks and ex_toks and (len(cand_toks & ex_toks) / min(len(cand_toks), len(ex_toks))) >= 0.75:
            return True
    return False


def _sanitize_context(ctx: str) -> str:
    safe, _ = clean_extracted_text(ctx, sanitize_directives=True)
    safe = re.sub(r"\[FILTERED_DIRECTIVE\][^.\n]*\.?", "", safe).strip()
    clean_lines: list[str] = []
    in_diag = False
    for ln in safe.splitlines():
        st = ln.strip()
        if st.startswith("[Diagram Text]"):
            in_diag = True
            continue
        if in_diag and st:
            toks = st.split()
            alpha_words = sum(1 for t in toks if re.match(r"^[A-Za-z]{4,}[.,:;!?']*$", t))
            if len(toks) >= 4 and (alpha_words / len(toks)) < 0.42:
                continue
        if st in {"[Table]", "[Chapter Outline]"}:
            continue
        clean_lines.append(st)
    return "\n".join(clean_lines).strip()


def _extract_key_facts(clean_ctx: str, topic_title: str = "") -> list[dict[str, str]]:
    """Extract clean (subject, definition, detail) educational facts, prioritizing definitional prose matching the topic."""
    facts: list[dict[str, str]] = []
    lines = [ln.strip() for ln in clean_ctx.splitlines() if ln.strip()]

    # 1. Extract definitional prose sentences FIRST ("X is ...", "X ensures ...", ignoring pure key:val table rows)
    prose_lines = [
        ln
        for ln in lines
        if sum(1 for seg in ln.split(";") if ":" in seg) < 2
    ]
    prose = " ".join(prose_lines)
    # Split on sentence punctuation OR semicolon clause boundaries when listing multiple items
    for sent in re.split(r"(?<=[.!?])\s+|;\s+", prose):
        s = re.sub(r"\s+", " ", sent).strip()
        if len(s) < 24 or len(s) > 280 or _REPEAT_WORD_RE.search(s) or _SLIDE_ARTIFACT_RE.search(s):
            continue
        m_def = re.match(
            r"^(?:\d+(?:\.\d+)?\.?\s*|[A-C]\.\s*)?([A-Za-z][A-Za-z0-9 &/\-()]{2,65}?)\s+"
            r"(is|are|refers to|means|involves|helps|ensures|ensure|preserves|preserve|prevents|prevent|persists|persist|define|defines|require|requires|enforce|enforces)\s+(.+)$",
            s,
            flags=re.IGNORECASE,
        )
        if m_def:
            term = re.sub(r"^(?:in\s+[a-z\s]+,\s*)", "", m_def.group(1).strip(), flags=re.IGNORECASE).strip()
            verb = m_def.group(2).strip()
            rhs = m_def.group(3).strip()
            term_words_low = [w.lower() for w in term.split()]
            has_broken_clause = len(term_words_low) >= 3 and any(
                w in {"ensuring", "protecting", "maintaining", "preventing", "keeping", "detecting", "that", "which", "where"}
                for w in term_words_low[1:]
            )
            if (
                3 <= len(term) <= 65
                and len(term.split()) <= 6
                and not has_broken_clause
                and not term.lower().startswith(("it ", "this ", "they ", "there ", "scenario", "the only ", "the goal", "the attaker"))
                and term.lower() not in _BAD_ANSWER_TOKENS
                and len(rhs) >= 18
                and not rhs.strip().endswith(("1", "2", "3", "4", "5"))
            ):
                facts.append(
                    {
                        "term": term,
                        "definition": f"{verb} {rhs}",
                        "full_sentence": s,
                        "kind": "definition",
                    }
                )

    # 2. Extract structured table rows second ("Hacker Type: White Hat; Definition: ...; Main Objective: ...")
    for ln in lines:
        if ";" in ln and ":" in ln:
            segs = [s.strip() for s in ln.split(";") if ":" in s]
            kv = {}
            for seg in segs:
                k, v = seg.split(":", 1)
                kv[k.strip().lower()] = v.strip()
            vals = list(kv.values())
            if len(vals) >= 2 and 3 <= len(vals[0]) <= 70 and len(vals[1]) >= 12:
                facts.append(
                    {
                        "term": vals[0],
                        "definition": vals[1],
                        "detail": "; ".join(f"{k.title()}: {v}" for k, v in list(kv.items())[2:4]),
                        "kind": "table_row",
                    }
                )

    # 3. Extract lettered/numbered or short standalone subheading + definition line
    for idx in range(len(lines) - 1):
        cur = lines[idx].strip()
        m_sec = re.match(r"^(?:[A-C]|\d+)\.\s+([A-Za-z][A-Za-z0-9 &/\-]{2,45}):?$", cur)
        sec_term = m_sec.group(1).strip() if m_sec else ""
        if not sec_term and re.match(r"^[A-Z][A-Za-z0-9 &/\-]{2,35}:?$", cur) and len(cur.split()) <= 4 and not cur.endswith("."):
            sec_term = cur.rstrip(":").strip()
        if sec_term:
            nxt = lines[idx + 1].strip()
            if (
                len(nxt) >= 24
                and nxt[0].isalpha()
                and not _SLIDE_ARTIFACT_RE.search(nxt)
                and not _REPEAT_WORD_RE.search(nxt)
                and sec_term.lower() not in _BAD_ANSWER_TOKENS
                and not sec_term.lower().startswith(("unit ", "chapter ", "example", "note", "table "))
            ):
                already_named = nxt.lower().startswith((sec_term.lower(), f"the {sec_term.lower()}"))
                if already_named:
                    full_s = nxt.rstrip(".") + "."
                    m_sub = re.match(r"^(?:the\s+)?" + re.escape(sec_term) + r"\s+((?:is|are|refers to|means|involves|helps)\s+.+)$", full_s, flags=re.IGNORECASE)
                    defn_str = m_sub.group(1).rstrip(".") if m_sub else f"involves {nxt[0].lower()}{nxt[1:].rstrip('.')}"
                else:
                    defn_str = f"involves {nxt[0].lower()}{nxt[1:].rstrip('.')}"
                    full_s = f"{sec_term} {defn_str}."
                facts.append(
                    {
                        "term": sec_term,
                        "definition": defn_str,
                        "full_sentence": full_s,
                        "kind": "definition",
                    }
                )

    # Prioritize facts matching topic_title so descriptive/concept Qs focus on the selected topic
    if topic_title:
        t_toks = {w for w in re.findall(r"[a-z0-9]+", topic_title.lower()) if len(w) >= 3}
        facts.sort(
            key=lambda f: (
                sum(1 for wt in t_toks if wt in f["term"].lower() or wt in f.get("full_sentence", "").lower()),
                1 if f["kind"] == "definition" else 0,
            ),
            reverse=True,
        )
    return facts


def _validate_generated_question(
    item: dict[str, Any],
    ctx_txt: str,
    quiz_type: str,
    existing_questions: list[str],
    existing_answers: list[str],
) -> bool:
    """Strict quality gate rejecting malformed, truncated, duplicated, trivial, or ungrounded questions."""
    q = (item.get("question") or "").strip()
    a = (item.get("correct_answer") or "").strip()
    if len(q) < 15 or len(a) < 2:
        return False
    if _REPEAT_WORD_RE.search(q) or _REPEAT_WORD_RE.search(a):
        return False
    if _SLIDE_ARTIFACT_RE.search(q) or _SLIDE_ARTIFACT_RE.search(a):
        return False
    if a.lower() in _BAD_ANSWER_TOKENS:
        return False
    if len(a) > 420 or "\n1." in a:
        return False
    if _is_near_duplicate(q, existing_questions, thresh=0.78):
        return False
    if quiz_type == "mcq" and _is_near_duplicate(a, existing_answers, thresh=0.88):
        return False

    # Verify non-trivial grounding in context
    if not _verify_grounding(a, ctx_txt):
        return False

    if quiz_type == "mcq":
        if not q.endswith("?"):
            return False
        dists = item.get("distractors") or []
        if len(dists) < 3:
            return False
        seen_opts = [a]
        for d in dists[:3]:
            ds = d.strip()
            if len(ds) < 2 or _GENERIC_BOILERPLATE_OPT.search(ds) or _SLIDE_ARTIFACT_RE.search(ds):
                return False
            if _is_near_duplicate(ds, seen_opts, thresh=0.75):
                return False
            seen_opts.append(ds)
    else:
        if len(a.split()) < 4:
            return False

    return True


def _verify_grounding(answer: str, context: str) -> bool:
    ans_toks = {w for w in re.findall(r"[a-z0-9]+", answer.lower()) if len(w) > 2}
    if not ans_toks:
        return False
    ctx_toks = set(re.findall(r"[a-z0-9]+", context.lower()))
    overlap = len(ans_toks & ctx_toks) / len(ans_toks)
    return overlap >= 0.35 and len(ans_toks & ctx_toks) >= min(2, len(ans_toks))


def _collect_distractor_pool(facts: list[dict[str, str]], corpus_contexts: list[dict[str, str]]) -> list[str]:
    """Build plausible in-domain distractor terms/phrases from sibling course concepts (never nonsense boilerplate)."""
    pool: list[str] = []
    for f in facts:
        if f.get("term"):
            pool.append(f["term"])
    for c in corpus_contexts:
        for f in _extract_key_facts(_sanitize_context(c["text"])):
            if f.get("term"):
                pool.append(f["term"])
    # Preserve order while deduplicating cleanly
    unique: list[str] = []
    for p in pool:
        if not _is_near_duplicate(p, unique, thresh=0.88) and len(p) <= 75:
            unique.append(p)
    return unique


def _generate_mcq_two_stage(
    context: str,
    difficulty: str,
    distractor_pool: list[str],
) -> dict[str, Any] | None:
    """Two-stage FLAN-T5 decoding: greedy Q+A + forced-prefix distractor sampling supplemented with corpus concepts."""
    import torch

    clean_ctx = _sanitize_context(context)
    if len(clean_ctx) < 40:
        return None
    prompt = f"generate mcq | difficulty: {difficulty} | context: {clean_ctx[:650]}"

    with get_model_manager().use_flant5(adapter_name="quiz_gen") as (tok, model):
        enc = tok(prompt, truncation=True, max_length=320, return_tensors="pt")
        with torch.no_grad():
            raw = tok.decode(model.generate(**enc, max_new_tokens=80, num_beams=2)[0], skip_special_tokens=True).strip()

        m_q = re.search(r"Question:\s*(.+?)\s*\|\|", raw)
        m_a = re.search(r"Answer:\s*(.+?)(?:\s*\|\||$)", raw)
        if not m_q or not m_a:
            return None
        q_txt, a_txt = m_q.group(1).strip(), m_a.group(1).strip()
        if not q_txt or not a_txt or len(q_txt) < 15:
            return None

        def _valid_dist(cand: str, existing: list[str]) -> bool:
            return (
                3 <= len(cand) <= 85
                and not cand.startswith("-")
                and bool(re.search(r"[a-zA-Z]{2,}", cand))
                and cand.lower() not in _BAD_ANSWER_TOKENS
                and not _SLIDE_ARTIFACT_RE.search(cand)
                and not _is_near_duplicate(cand, existing)
            )

        dists: list[str] = []
        # Prefer grounded in-corpus sibling terms FIRST so options are educationally plausible
        for cand in distractor_pool:
            if _valid_dist(cand, [a_txt, *dists]):
                dists.append(cand)
            if len(dists) >= 3:
                break

        for m_d in re.finditer(r"Distractor\d+\s*:\s*([^|]+)", raw):
            if len(dists) >= 3:
                break
            cand = m_d.group(1).strip()
            if _valid_dist(cand, [a_txt, *dists]):
                dists.append(cand)

        if len(dists) < 3:
            prefix_str = f"<pad> Question: {q_txt} || Answer: {a_txt} || Distractor1:"
            dec_ids = tok(prefix_str, add_special_tokens=False, return_tensors="pt").input_ids
            with torch.no_grad():
                samp_ids = model.generate(
                    **enc,
                    decoder_input_ids=dec_ids,
                    max_new_tokens=36,
                    do_sample=True,
                    top_p=0.92,
                    top_k=50,
                    temperature=0.85,
                    num_return_sequences=4,
                )
            for s in tok.batch_decode(samp_ids, skip_special_tokens=True):
                for m_d in re.finditer(r"Distractor\d+\s*:\s*([^|]+)", s):
                    cand = m_d.group(1).strip()
                    if _valid_dist(cand, [a_txt, *dists]):
                        dists.append(cand)
                        if len(dists) >= 3:
                            break
                if len(dists) >= 3:
                    break

    if len(dists) < 3:
        return None
    return {"question": q_txt, "correct_answer": a_txt, "distractors": dists[:3]}


def _synthesize_grounded_item(
    clean_ctx: str,
    facts: list[dict[str, str]],
    topic_title: str,
    quiz_type: str,
    difficulty: str,
    distractor_pool: list[str],
    item_idx: int,
) -> dict[str, Any] | None:
    """Create crisp, conceptually accurate questions from extracted educational facts & tables."""
    if not facts:
        return None

    fact = facts[item_idx % len(facts)]
    term = fact["term"]
    defn = fact["definition"]

    if quiz_type == "mcq":
        # Choose question stem matching concept vs table
        if fact["kind"] == "table_row":
            prompt_desc = re.sub(r"^(is|are)\s+", "", defn, flags=re.IGNORECASE).rstrip(".")
            q_txt = f"Which concept or mechanism matches the following description: {prompt_desc}?"
            correct = term
        else:
            clean_rhs = re.sub(r"^(?:the|a|an)\s+", "", defn, flags=re.IGNORECASE)
            if difficulty == "hard" and len(fact.get("full_sentence", "")) > 40:
                q_txt = f"In the context of {topic_title}, which term is described as {clean_rhs.rstrip('.')}?"
            else:
                q_txt = f"Which term best fits: something that {clean_rhs.rstrip('.')}?"
            correct = term

        dists = [cand for cand in distractor_pool if not _is_near_duplicate(cand, [correct]) and cand.lower() not in _BAD_ANSWER_TOKENS][:3]
        if len(dists) < 3:
            # Generate plausible short contrast distractors from definitions of other facts
            for other in facts:
                if other["term"] != correct and not _is_near_duplicate(other["term"], [correct, *dists]):
                    dists.append(other["term"])
                if len(dists) >= 3:
                    break
        if len(dists) < 3:
            return None
        return {"question": q_txt, "correct_answer": correct, "distractors": dists[:3]}

    if quiz_type == "comparison" and len(facts) >= 2:
        f1 = facts[item_idx % len(facts)]
        f2 = facts[(item_idx + 1) % len(facts)]
        if f1["term"] != f2["term"]:
            return {
                "question": f"Compare and differentiate between {f1['term']} and {f2['term']} based on your study materials.",
                "correct_answer": f"{f1['term']} {f1['definition'].rstrip('.')}; whereas {f2['term']} {f2['definition'].rstrip('.')}.",
                "distractors": [],
            }

    if quiz_type == "application":
        if fact.get("detail"):
            return {
                "question": f"How would {term} be applied in practice, and what is its key objective?",
                "correct_answer": f"{term} {defn.rstrip('.')} ({fact['detail']}).",
                "distractors": [],
            }
        return {
            "question": f"Given a scenario involving {topic_title}, explain when and why you would apply {term}.",
            "correct_answer": f"{term} {defn.rstrip('.')}.",
            "distractors": [],
        }

    if quiz_type in {"short_answer", "conceptual", "descriptive", "flashcard"}:
        same_topic = term.lower() == topic_title.lower() or topic_title.lower() in term.lower()
        if quiz_type == "short_answer":
            q_stem = f"Briefly define {term} and its core purpose." if same_topic else f"Briefly define {term} in the context of {topic_title}."
        else:
            q_stem = f"Explain {term}, its core working, and why it is important." if same_topic else f"Explain {term} and its significance in {topic_title}."
        ans = fact.get("full_sentence") or f"{term}: {defn.rstrip('.')}."
        if fact.get("detail"):
            ans = f"{ans} ({fact['detail']})"
        return {"question": q_stem, "correct_answer": ans, "distractors": []}

    return None


def _retrieve_topic_contexts(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    topic: SyllabusTopic | None,
    subject_id: str | None,
    unit_number: int | None = None,
    document_ids: list[str] | None = None,
    limit: int = 8,
) -> list[dict[str, str]]:
    contexts: list[dict[str, str]] = []
    clean_doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    if topic is not None and not clean_doc_ids:
        mapped = (
            db.query(DocumentChunk)
            .join(TopicMapping, TopicMapping.chunk_id == DocumentChunk.id)
            .filter(TopicMapping.topic_id == topic.id, DocumentChunk.user_id == user_id)
            .limit(limit)
            .all()
        )
        for ch in mapped:
            if "[Chapter Outline]" in ch.text_content:
                continue
            doc = ch.document
            contexts.append(
                {
                    "text": ch.text_content,
                    "citation": f"{doc.original_filename}, {build_chunk_ref_label(ch, doc.doc_format)}",
                }
            )

    if len(contexts) < limit:
        topic_toks: set[str] = set()
        if topic is not None:
            query = f"{topic.topic_title} ({topic.unit_title})"
            topic_toks = {
                w
                for w in re.findall(r"[a-z0-9]+", topic.topic_title.lower())
                if len(w) >= 3 and w not in {"and", "the", "for", "with", "security", "overview", "concepts", "basics"}
            }
            if "cia" in topic.topic_title.lower():
                topic_toks.update({"confidentiality", "integrity", "availability"})
            if "osint" in topic.topic_title.lower():
                topic_toks.update({"open", "source", "intelligence"})
        elif unit_number is not None and subject_id:
            u_topics = (
                db.query(SyllabusTopic)
                .join(Syllabus, SyllabusTopic.syllabus_id == Syllabus.id)
                .filter(
                    Syllabus.user_id == user_id,
                    Syllabus.subject_id == subject_id,
                    SyllabusTopic.unit_number == unit_number,
                    SyllabusTopic.material_coverage_status.in_(["covered", "partial"]),
                )
                .limit(5)
                .all()
            )
            query = "; ".join(t.topic_title for t in u_topics) if u_topics else f"Unit {unit_number} concepts"
        else:
            query = "key definitions principles mechanisms examples"

        q_emb = embed_texts([query])[0]
        res = vector_store.query_user_chunks(
            user_id=user_id,
            query_embedding=q_emb,
            n_results=max(limit, 8),
            subject_id=subject_id,
            document_ids=clean_doc_ids or None,
        )
        for txt, dist, meta in zip(
            res.get("documents", [[]])[0],
            res.get("distances", [[]])[0],
            res.get("metadatas", [[]])[0],
        ):
            if "[Chapter Outline]" in txt or "subscribe to" in txt.lower():
                continue
            dense_sim = 1.0 - float(dist)
            if topic is not None and not clean_doc_ids:
                # Refuse weak or unrelated chunks unless user explicitly scoped selected document_ids
                min_sim = 0.52 if contexts else 0.48
                if dense_sim < min_sim:
                    continue
                if topic_toks:
                    chunk_words = set(re.findall(r"[a-z0-9]+", txt.lower()))
                    hits = sum(1 for tw in topic_toks if tw in chunk_words)
                    if topic.material_coverage_status == "missing" and hits < len(topic_toks):
                        continue
                    if hits == 0:
                        continue
            cit = f"{meta.get('source_filename', 'Document')}, {meta.get('ref_label', 'p. 1')}"
            if all(c["text"] != txt for c in contexts):
                contexts.append({"text": txt, "citation": cit})

    return contexts[:limit]


def generate_topic_quiz(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    topic_id: str | None = None,
    subject_id: str | None = None,
    unit_number: int | None = None,
    document_ids: list[str] | None = None,
    difficulty: str = "medium",
    quiz_type: str = "mcq",
    num_questions: int = 3,
) -> GeneratedQuizSummary:
    """Generate validated grounded assessments strictly scoped to selected topic/subject or document_ids."""
    topic = db.get(SyllabusTopic, topic_id) if topic_id else None
    topic_title = topic.topic_title if topic else (f"Unit {unit_number}" if unit_number else "Subject Concepts")
    contexts = _retrieve_topic_contexts(
        db,
        vector_store,
        user_id,
        topic,
        subject_id,
        unit_number=unit_number,
        document_ids=document_ids,
        limit=max(6, num_questions * 2),
    )

    quiz = Quiz(user_id=user_id, topic_id=topic_id, difficulty=difficulty, quiz_type=quiz_type)
    db.add(quiz)
    db.flush()

    if not contexts:
        db.commit()
        return GeneratedQuizSummary(
            quiz.id,
            topic_id,
            difficulty,
            quiz_type,
            0,
            0,
            warning_message=f"Insufficient study materials found for '{topic_title}'. Upload notes covering this topic first.",
            questions=[],
        )

    all_distractor_pool = _collect_distractor_pool([], contexts)
    created_qs: list[dict[str, Any]] = []
    existing_questions: list[str] = []
    existing_answers: list[str] = []
    fallback_cnt = 0

    for i in range(num_questions):
        chosen_item = None
        chosen_ctx = ""
        chosen_cit = ""

        # Try up to len(contexts) contexts so we do not reuse weak chunks if better ones exist
        for offset in range(len(contexts)):
            ctx_item = contexts[(i + offset) % len(contexts)]
            clean_ctx = _sanitize_context(ctx_item["text"])
            if len(clean_ctx) < 40:
                continue
            facts = _extract_key_facts(clean_ctx, topic_title)
            cit = ctx_item["citation"]

            if quiz_type == "mcq":
                for _attempt in range(2):
                    cand = _generate_mcq_two_stage(clean_ctx, difficulty, all_distractor_pool)
                    if cand and _validate_generated_question(cand, clean_ctx, "mcq", existing_questions, existing_answers):
                        chosen_item = cand
                        chosen_ctx = clean_ctx
                        chosen_cit = cit
                        break
                if chosen_item:
                    break

            # Validated grounded synthesis (for descriptive/short_answer/comparison/application, OR MCQ if T5 failed validation gate)
            synth = _synthesize_grounded_item(clean_ctx, facts, topic_title, quiz_type, difficulty, all_distractor_pool, i + offset)
            if synth and _validate_generated_question(synth, clean_ctx, quiz_type, existing_questions, existing_answers):
                chosen_item = synth
                chosen_ctx = clean_ctx
                chosen_cit = cit
                if quiz_type == "mcq":
                    fallback_cnt += 1
                break

        if chosen_item is None:
            continue

        existing_questions.append(chosen_item["question"])
        existing_answers.append(chosen_item["correct_answer"])

        if quiz_type == "mcq":
            opts = [chosen_item["correct_answer"], *chosen_item["distractors"][:3]]
            random.Random(42 + i).shuffle(opts)
            options_json = json.dumps(opts, ensure_ascii=False)
        else:
            options_json = None

        explanation = f"Source ({chosen_cit}): {chosen_ctx[:220]}"
        q_row = QuizQuestion(
            quiz_id=quiz.id,
            question_text=chosen_item["question"],
            options_json=options_json,
            correct_answer=chosen_item["correct_answer"],
            explanation=explanation,
            source_citation=chosen_cit,
            grounding_verified=True,
        )
        db.add(q_row)
        db.flush()

        created_qs.append(
            {
                "question_id": q_row.id,
                "question_text": q_row.question_text,
                "options": json.loads(options_json) if options_json else [],
                "correct_answer": q_row.correct_answer,
                "explanation": q_row.explanation,
                "source_citation": q_row.source_citation,
                "grounding_verified": True,
            }
        )

    db.commit()
    warn = None
    if len(created_qs) < num_questions:
        warn = (
            f"Generated {len(created_qs)}/{num_questions} validated questions from available materials for '{topic_title}' "
            f"(filtered out low-quality or unsupported candidates)."
        )
    return GeneratedQuizSummary(
        quiz_id=quiz.id,
        topic_id=topic_id,
        difficulty=difficulty,
        quiz_type=quiz_type,
        question_count=len(created_qs),
        fallback_used_count=fallback_cnt,
        warning_message=warn,
        questions=created_qs,
    )
