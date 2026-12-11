"""Grounded Smart Revision workspace service: Key Concepts, Summaries, Visuals, SM-2 Flashcards, and Exam Sheets."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import re
from typing import Any

from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import (
    DocumentChunk,
    FlashcardReview,
    RevisionArtifact,
    StudyPlan,
    StudyTask,
    Subject,
    Syllabus,
    SyllabusTopic,
    TopicMapping,
)
from app.services.embedding_service import build_chunk_ref_label
from app.services.quiz_service import (
    _extract_key_facts,
    _is_near_duplicate,
    _retrieve_topic_contexts,
    _sanitize_context,
)

_ACRONYM_PARENS_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9&/\-\s]{4,52}?)\s*\(([A-Z][A-Z0-9\-]{1,10})\)"
)
_ACRONYM_COLON_RE = re.compile(
    r"\b([A-Z]{2,8})\s*(?::|-|stands for|refers to|means)\s*([A-Z][a-zA-Z0-9\s,&/\-]{4,60})"
)
_FORMULA_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_\s]{1,28}=\s*[A-Za-z0-9_()+*/\-\s.%]{3,50})"
)
_SEQUENTIAL_STAGE_RE = re.compile(
    r"(?:\bphase\s*\d+|\bstage\s*\d+|\bstep\s*\d+|^\s*\d+[.)]\s+[A-Z]|→|->)",
    flags=re.IGNORECASE | re.MULTILINE,
)
_SEQUENTIAL_TITLE_HINTS = {
    "chain", "lifecycle", "methodology", "phases", "stages", "steps",
    "workflow", "process", "pipeline", "procedure", "cycle",
}
_COMPARE_HINTS = {"vs", "versus", "difference", "differences", "compare", "comparison", "types"}
_EXAMPLE_MARKER_RE = re.compile(
    r"\b(?:for example|e\.g\.|such as|including|scenario|use case|used in|tools?|nmap|maltego|shodan|wireshark)\b",
    flags=re.IGNORECASE,
)


def _card_key(front: str) -> str:
    norm = re.sub(r"\s+", " ", front.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:24]


def _gather_revision_contexts(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    subject_id: str | None,
    topic_id: str | None,
    unit_number: int | None,
    document_ids: list[str] | None = None,
) -> tuple[str, SyllabusTopic | None, list[SyllabusTopic], list[dict[str, str]]]:
    """Gather strictly grounded deduplicated contexts honoring optional document_ids scoping."""
    clean_doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    topic = db.get(SyllabusTopic, topic_id) if topic_id else None
    child_topics: list[SyllabusTopic] = []
    if topic is not None:
        child_topics = (
            db.query(SyllabusTopic)
            .filter(SyllabusTopic.parent_topic_id == topic.id)
            .order_by(SyllabusTopic.order_index.asc())
            .all()
        )
        concept_title = topic.topic_title
        eff_subject_id = subject_id
        if eff_subject_id is None:
            syl = db.get(Syllabus, topic.syllabus_id)
            eff_subject_id = syl.subject_id if syl else None
    elif unit_number is not None:
        concept_title = f"Unit {unit_number} Revision"
        eff_subject_id = subject_id
    elif subject_id:
        subj = db.get(Subject, subject_id)
        concept_title = subj.name if subj else "Subject Revision"
        eff_subject_id = subject_id
    else:
        concept_title = "Study Material Revision"
        eff_subject_id = None

    contexts: list[dict[str, str]] = []
    seed_slides: list[tuple[str, int]] = []
    title_toks = {
        w for w in re.findall(r"[a-z0-9]+", concept_title.lower())
        if len(w) >= 3 and w not in {"and", "the", "for", "with", "types", "steps"}
    }
    if "cia" in concept_title.lower():
        title_toks.update({"confidentiality", "integrity", "availability"})

    # 1. Gather strongly mapped TopicMapping chunks first (unless explicitly scoped to selected documents)
    if topic is not None and not clean_doc_ids:
        topic_ids = [topic.id, *[c.id for c in child_topics]]
        mapped_rows = (
            db.query(TopicMapping, DocumentChunk)
            .join(DocumentChunk, TopicMapping.chunk_id == DocumentChunk.id)
            .filter(TopicMapping.topic_id.in_(topic_ids), DocumentChunk.user_id == user_id)
            .order_by(TopicMapping.similarity_score.desc())
            .limit(12)
            .all()
        )
        top_sim = mapped_rows[0][0].similarity_score if mapped_rows else 0.0
        for m, ch in mapped_rows:
            if "[Chapter Outline]" in ch.text_content:
                continue
            low_txt = ch.text_content.lower()
            lexical_hit = any(tw in low_txt for tw in title_toks) if title_toks else True
            # Drop weak or non-lexical cross-topic mappings when strong mappings exist
            if top_sim >= 0.72 and not lexical_hit and m.similarity_score < 0.76:
                continue
            doc = ch.document
            cit = f"{doc.original_filename}, {build_chunk_ref_label(ch, doc.doc_format)}"
            contexts.append({"text": ch.text_content, "citation": cit, "lex": 1 if lexical_hit else 0})
            if ch.slide_number is not None and (m.similarity_score >= 0.70 or lexical_hit):
                seed_slides.append((ch.document_id, ch.slide_number))

        # 2. Expand adjacent sequential slides (S+1..S+3) e.g. Cyber Kill Chain (Slides 24-27) & CIA Triad (Slides 19-21)
        for doc_id, s_num in list(dict.fromkeys(seed_slides))[:3]:
            adj_chunks = (
                db.query(DocumentChunk)
                .filter(
                    DocumentChunk.user_id == user_id,
                    DocumentChunk.document_id == doc_id,
                    DocumentChunk.slide_number.in_([s_num + 1, s_num + 2, s_num + 3]),
                )
                .order_by(DocumentChunk.slide_number.asc(), DocumentChunk.chunk_index.asc())
                .all()
            )
            for adj in adj_chunks:
                if "[Chapter Outline]" in adj.text_content:
                    continue
                low_adj = adj.text_content.lower()
                continues_seq = bool(re.search(r"(?:^[1-9]\.|^[a-c]\.)", adj.text_content.strip(), flags=re.IGNORECASE | re.MULTILINE))
                lexical_adj = any(tw in low_adj for tw in title_toks) if title_toks else False
                if continues_seq or lexical_adj:
                    doc = adj.document
                    cit = f"{doc.original_filename}, {build_chunk_ref_label(adj, doc.doc_format)}"
                    if all(c["citation"] != cit or c["text"] != adj.text_content for c in contexts):
                        contexts.append({"text": adj.text_content, "citation": cit, "lex": 1 if (lexical_adj or continues_seq) else 0})

    # 3. Only fall back to vector search if mapped chunks are sparse (<2) or document_ids scoped
    if len(contexts) < 2:
        fallback_ctxs = _retrieve_topic_contexts(
            db,
            vector_store,
            user_id,
            topic,
            eff_subject_id,
            unit_number=unit_number,
            document_ids=clean_doc_ids or None,
            limit=8,
        )
        for fc in fallback_ctxs:
            if all(c["text"] != fc["text"] for c in contexts):
                low_fc = fc["text"].lower()
                contexts.append({**fc, "lex": 1 if (title_toks and any(tw in low_fc for tw in title_toks)) else 0})

    # Prefer lexical-matching chunks when multiple strong lexical hits exist
    lex_contexts = [c for c in contexts if c.get("lex", 0) == 1]
    use_contexts = lex_contexts if len(lex_contexts) >= 2 else contexts

    # Clean texts and deduplicate near-identical snippets, ranking exact concept/phrase matches highest
    cleaned: list[dict[str, Any]] = []
    by_cit_best: dict[str, dict[str, Any]] = {}
    phrase_low = concept_title.lower()
    for c in use_contexts:
        clean_txt = _sanitize_context(c["text"])
        if len(clean_txt) < 35:
            continue
        cit = c["citation"]
        low_clean = clean_txt.lower()
        score = (
            (3 if phrase_low in low_clean else 0)
            + sum(1 for tw in title_toks if tw in low_clean)
            + int(c.get("lex", 0))
        )
        prev = by_cit_best.get(cit)
        if prev is None or (len(clean_txt) > len(prev["text"]) and "[Diagram Text]" not in clean_txt):
            by_cit_best[cit] = {"text": clean_txt, "citation": cit, "_score": score}

    ordered = sorted(by_cit_best.values(), key=lambda x: x["_score"], reverse=True)
    for item in ordered[:8]:
        cleaned.append({"text": item["text"], "citation": item["citation"]})

    return concept_title, topic, child_topics, cleaned


def _extract_acronyms_and_formulas(contexts: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    acronyms: list[dict[str, str]] = []
    seen_acr: set[str] = set()
    formulas: list[dict[str, str]] = []
    seen_form: set[str] = set()

    for c in contexts:
        txt = c["text"]
        cit = c["citation"]
        for m in _ACRONYM_PARENS_RE.finditer(txt):
            raw_full = re.sub(r"\s+", " ", m.group(1)).strip(" :;-")
            short = m.group(2).strip()
            if short not in seen_acr and 2 <= len(short) <= 10:
                words = raw_full.split()
                # Match trailing slice whose initials/subwords align with the acronym (e.g. Multi-factor authentication -> MFA)
                first_ch = short[0].lower()
                best_slice = words
                for idx in range(len(words)):
                    if words[idx].lower().startswith(first_ch) and 2 <= len(words) - idx <= max(4, len(short) + 1):
                        best_slice = words[idx:]
                        break
                full = " ".join(best_slice)
                if len(full.split()) >= 2:
                    seen_acr.add(short)
                    acronyms.append({"short": short, "full_form": full, "citation": cit})
        for m in _ACRONYM_COLON_RE.finditer(txt):
            short = m.group(1).strip()
            full = re.sub(r"\s+", " ", m.group(2)).strip(" :;-.")
            if short not in seen_acr and 2 <= len(short) <= 8 and 2 <= len(full.split()) <= 7:
                seen_acr.add(short)
                acronyms.append({"short": short, "full_form": full, "citation": cit})
        for m in _FORMULA_RE.finditer(txt):
            expr = re.sub(r"\s+", " ", m.group(1)).strip()
            if expr.lower() not in seen_form and len(expr) >= 8 and "=" in expr:
                seen_form.add(expr.lower())
                formulas.append({"expression": expr, "citation": cit})

    return acronyms[:8], formulas[:5]


def _extract_bullets_and_rows(contexts: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    bullets: list[dict[str, str]] = []
    table_rows: list[dict[str, Any]] = []
    seen_b: list[str] = []

    for c in contexts:
        cit = c["citation"]
        for raw_ln in c["text"].splitlines():
            ln = re.sub(r"^[•\-*▪]+\s*", "", raw_ln).strip()
            if len(ln) < 18 or len(ln) > 260:
                continue
            if ";" in ln and ":" in ln:
                kv: dict[str, str] = {}
                for seg in ln.split(";"):
                    if ":" in seg:
                        k, v = seg.split(":", 1)
                        k_c, v_c = k.strip(), v.strip()
                        if k_c and v_c:
                            kv[k_c] = v_c
                if len(kv) >= 2:
                    table_rows.append({"row": kv, "citation": cit})
                    continue
            if not _is_near_duplicate(ln, seen_b, thresh=0.78):
                seen_b.append(ln)
                bullets.append({"text": ln, "citation": cit})

    return bullets, table_rows


def _build_keywords_content(
    concept_title: str, contexts: list[dict[str, str]]
) -> tuple[dict[str, Any], list[str]]:
    acronyms, formulas = _extract_acronyms_and_formulas(contexts)
    all_facts: list[dict[str, str]] = []
    citations: list[str] = []

    for c in contexts:
        if c["citation"] not in citations:
            citations.append(c["citation"])
        for f in _extract_key_facts(c["text"], concept_title):
            f["citation"] = c["citation"]
            all_facts.append(f)

    terms: list[dict[str, str]] = []
    seen_terms: list[str] = []
    for acr in acronyms:
        terms.append(
            {
                "term": f"{acr['short']} ({acr['full_form']})",
                "definition": f"Full form of {acr['short']}: {acr['full_form']}.",
                "category": "acronym",
                "citation": acr["citation"],
            }
        )
        seen_terms.append(acr["short"])

    for f in all_facts:
        t = f["term"].strip()
        if _is_near_duplicate(t, seen_terms, thresh=0.82):
            continue
        seen_terms.append(t)
        defn = f.get("full_sentence") or f"{t} {f['definition']}."
        terms.append(
            {
                "term": t,
                "definition": defn[:220],
                "category": "concept",
                "citation": f["citation"],
            }
        )
        if len(terms) >= 12:
            break

    bullets, _ = _extract_bullets_and_rows(contexts)
    essential_points = [
        {"point": b["text"][:200], "citation": b["citation"]}
        for b in bullets
        if len(b["text"]) >= 28 and not b["text"].lower().startswith(("example", "note:"))
    ][:8]

    return {
        "concept_title": concept_title,
        "acronyms": acronyms,
        "terms": terms,
        "formulas": formulas,
        "essential_points": essential_points,
    }, citations


def _build_summary_content(
    concept_title: str,
    child_topics: list[SyllabusTopic],
    contexts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    all_facts: list[dict[str, str]] = []
    citations: list[str] = []
    for c in contexts:
        if c["citation"] not in citations:
            citations.append(c["citation"])
        for f in _extract_key_facts(c["text"], concept_title):
            f["citation"] = c["citation"]
            all_facts.append(f)

    bullets, table_rows = _extract_bullets_and_rows(contexts)
    title_toks = {w for w in re.findall(r"[a-z0-9]+", concept_title.lower()) if len(w) >= 3}

    # Pick strongest definition matching concept_title
    definition = ""
    def_cit = citations[0] if citations else ""
    for f in all_facts:
        ft = f["term"].lower()
        if title_toks and any(tw in ft for tw in title_toks):
            definition = f.get("full_sentence") or f"{f['term']} {f['definition']}."
            def_cit = f["citation"]
            break
    if not definition and all_facts:
        f0 = all_facts[0]
        definition = f0.get("full_sentence") or f"{f0['term']} {f0['definition']}."
        def_cit = f0["citation"]
    if not definition and bullets:
        definition = bullets[0]["text"]
        def_cit = bullets[0]["citation"]

    # Core idea (purpose/goal/importance sentence if distinct from definition)
    core_idea = ""
    for b in bullets:
        low = b["text"].lower()
        if any(k in low for k in ("goal", "purpose", "important", "fundamental", "helps", "ensures", "allows", "used to")):
            if b["text"][:40].lower() != definition[:40].lower():
                core_idea = b["text"]
                break
    if not core_idea and len(all_facts) > 1:
        f1 = all_facts[1]
        core_idea = f1.get("full_sentence") or f"{f1['term']} {f1['definition']}."

    # Components (child subtopics, table rows, or distinct extracted terms)
    components: list[dict[str, str]] = []
    seen_comp: list[str] = []
    for tr in table_rows:
        vals = list(tr["row"].values())
        name = vals[0]
        desc = "; ".join(f"{k}: {v}" for k, v in list(tr["row"].items())[1:3])
        if not _is_near_duplicate(name, seen_comp):
            seen_comp.append(name)
            components.append({"name": name, "detail": desc, "citation": tr["citation"]})

    for f in all_facts:
        if f["term"].lower() == concept_title.lower():
            continue
        if not _is_near_duplicate(f["term"], seen_comp) and len(components) < 7:
            seen_comp.append(f["term"])
            components.append(
                {
                    "name": f["term"],
                    "detail": (f.get("full_sentence") or f["definition"])[:200],
                    "citation": f["citation"],
                }
            )

    if not components and child_topics:
        for ch in child_topics[:6]:
            components.append({"name": ch.topic_title, "detail": ch.description or "Subtopic in syllabus", "citation": def_cit})

    # Working / Explanation bullets
    working: list[dict[str, str]] = []
    seen_work: list[str] = [definition, core_idea]
    for b in bullets:
        if _EXAMPLE_MARKER_RE.search(b["text"]):
            continue
        if len(b["text"]) >= 25 and not _is_near_duplicate(b["text"], seen_work, thresh=0.72):
            seen_work.append(b["text"])
            working.append({"point": b["text"], "citation": b["citation"]})
        if len(working) >= 6:
            break

    # Explicit Applications / Examples only when supported by uploaded materials
    examples: list[dict[str, str]] = []
    seen_ex: list[str] = []
    for b in bullets:
        if _EXAMPLE_MARKER_RE.search(b["text"]) and not _is_near_duplicate(b["text"], seen_ex, thresh=0.75):
            seen_ex.append(b["text"])
            examples.append({"example": b["text"], "citation": b["citation"]})
        if len(examples) >= 5:
            break

    return {
        "concept_title": concept_title,
        "definition": definition,
        "definition_citation": def_cit,
        "core_idea": core_idea,
        "components": components,
        "working_explanation": working,
        "applications_examples": examples,
    }, citations


def _mermaid_safe(txt: str, max_len: int = 48) -> str:
    clean = re.sub(r'["`\[\]{}()<>|;#]', " ", txt)
    clean = re.sub(r"\s+", " ", clean).strip(" .:-")
    if len(clean) > max_len:
        clean = clean[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return clean or "Concept"


def _build_visual_content(
    concept_title: str,
    child_topics: list[SyllabusTopic],
    contexts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    citations = list(dict.fromkeys(c["citation"] for c in contexts))
    full_txt = "\n".join(c["text"] for c in contexts)
    bullets, table_rows = _extract_bullets_and_rows(contexts)
    facts = _extract_key_facts("\n".join(c["text"] for c in contexts), concept_title)

    title_words = set(re.findall(r"[a-z]+", concept_title.lower()))

    # 1. Detect sequential steps from numbered/phase/stage headings (single-line or heading+next-line)
    seq_steps: list[tuple[str, str]] = []
    all_lines = [ln.strip() for ln in full_txt.splitlines() if ln.strip()]
    for idx, st in enumerate(all_lines):
        m_stage = re.match(
            r"^(?:Phase|Stage|Step)?\s*(\d+)[.:)\-]\s*([A-Za-z][A-Za-z0-9 &/\-()]{2,48}?)(?::\s*(.*))?$",
            st,
            flags=re.IGNORECASE,
        )
        if m_stage:
            step_lbl = m_stage.group(2).strip(" :")
            step_desc = (m_stage.group(3) or "").strip()
            if not step_desc and idx + 1 < len(all_lines):
                step_desc = all_lines[idx + 1][:160]
            if len(step_lbl.split()) <= 6 and not any(step_lbl.lower() == s[0].lower() for s in seq_steps):
                seq_steps.append((step_lbl, step_desc))

    # 2. Detect comparison table vs true sequential workflow cleanly
    has_compare = (len(table_rows) >= 2) or (
        bool(title_words & _COMPARE_HINTS) and len(facts) >= 2
    )
    has_seq_markers = (
        not (title_words & _COMPARE_HINTS)
        and len(seq_steps) >= 3
        and (bool(title_words & _SEQUENTIAL_TITLE_HINTS) or bool(_SEQUENTIAL_STAGE_RE.search(full_txt)))
    )

    if has_seq_markers:
        diagram_type = "flowchart"
        rationale = f"Sequential flowchart chosen because '{concept_title}' follows {len(seq_steps)} ordered stages/steps."
        mermaid_lines = ["flowchart TD"]
        nodes = []
        edges = []
        for idx, (lbl, desc) in enumerate(seq_steps[:8]):
            nid = f"S{idx + 1}"
            safe_lbl = _mermaid_safe(f"{idx + 1}. {lbl}")
            mermaid_lines.append(f'  {nid}["{safe_lbl}"]')
            nodes.append({"id": nid, "label": lbl, "detail": desc})
            if idx > 0:
                mermaid_lines.append(f"  S{idx} --> {nid}")
                edges.append({"from": f"S{idx}", "to": nid, "label": "next"})
        return {
            "concept_title": concept_title,
            "diagram_type": diagram_type,
            "rationale": rationale,
            "mermaid_code": "\n".join(mermaid_lines),
            "nodes": nodes,
            "edges": edges,
            "table": None,
        }, citations

    if has_compare and table_rows:
        diagram_type = "comparison_table"
        cols = list(table_rows[0]["row"].keys())[:4]
        rows = []
        for tr in table_rows[:6]:
            rows.append([tr["row"].get(col, "-") for col in cols])
        mermaid_lines = ["flowchart LR", f'  Root["{_mermaid_safe(concept_title)}"]']
        nodes = [{"id": "Root", "label": concept_title, "detail": "Comparison overview"}]
        edges = []
        for idx, row in enumerate(rows):
            nid = f"C{idx + 1}"
            lbl = row[0] if row else f"Item {idx + 1}"
            desc = row[1] if len(row) > 1 else ""
            mermaid_lines.append(f'  {nid}["{_mermaid_safe(lbl)}"]')
            mermaid_lines.append(f"  Root --> {nid}")
            nodes.append({"id": nid, "label": lbl, "detail": desc})
            edges.append({"from": "Root", "to": nid, "label": "variant"})
        return {
            "concept_title": concept_title,
            "diagram_type": diagram_type,
            "rationale": f"Comparison table & overview chosen to contrast distinct concepts/types in '{concept_title}'.",
            "mermaid_code": "\n".join(mermaid_lines),
            "nodes": nodes,
            "edges": edges,
            "table": {"columns": cols, "rows": rows},
        }, citations

    # 3. Default: Concept Map / Hierarchy (for non-sequential pillars like CIA Triad, OSINT, Hacker Types)
    diagram_type = "concept_map"
    rationale = f"Concept map chosen because '{concept_title}' represents related pillars/principles rather than a linear timeline."
    branches: list[dict[str, str]] = []
    seen_br: list[str] = [concept_title]

    if child_topics:
        for ch in child_topics[:6]:
            if not _is_near_duplicate(ch.topic_title, seen_br):
                seen_br.append(ch.topic_title)
                detail = ""
                for f in facts:
                    if ch.topic_title.lower() in f["term"].lower() or f["term"].lower() in ch.topic_title.lower():
                        detail = f["definition"]
                        break
                branches.append({"label": ch.topic_title, "detail": detail})

    for f in facts:
        if len(branches) >= 6:
            break
        if not _is_near_duplicate(f["term"], seen_br):
            seen_br.append(f["term"])
            branches.append({"label": f["term"], "detail": f["definition"]})

    if not branches:
        for b in bullets[:4]:
            short_b = b["text"].split(":")[0][:40] if ":" in b["text"] else " ".join(b["text"].split()[:5])
            if not _is_near_duplicate(short_b, seen_br):
                seen_br.append(short_b)
                branches.append({"label": short_b, "detail": b["text"]})

    mermaid_lines = ["flowchart TD", f'  Root["{_mermaid_safe(concept_title)}"]']
    nodes = [{"id": "Root", "label": concept_title, "detail": "Core concept"}]
    edges = []
    for idx, br in enumerate(branches[:6]):
        bid = f"B{idx + 1}"
        mermaid_lines.append(f'  {bid}["{_mermaid_safe(br["label"])}"]')
        mermaid_lines.append(f"  Root --> {bid}")
        nodes.append({"id": bid, "label": br["label"], "detail": br["detail"]})
        edges.append({"from": "Root", "to": bid, "label": "includes"})
        if br["detail"]:
            did = f"D{idx + 1}"
            short_det = _mermaid_safe(br["detail"], max_len=44)
            mermaid_lines.append(f'  {did}["{short_det}"]')
            mermaid_lines.append(f"  {bid} -.-> {did}")

    return {
        "concept_title": concept_title,
        "diagram_type": diagram_type,
        "rationale": rationale,
        "mermaid_code": "\n".join(mermaid_lines),
        "nodes": nodes,
        "edges": edges,
        "table": None,
    }, citations


def _build_flashcards_content(
    concept_title: str, contexts: list[dict[str, str]]
) -> tuple[dict[str, Any], list[str]]:
    cards: list[dict[str, str]] = []
    seen_fronts: list[str] = []
    citations: list[str] = []

    for c in contexts:
        cit = c["citation"]
        if cit not in citations:
            citations.append(cit)
        for f in _extract_key_facts(c["text"], concept_title):
            term = f["term"]
            front = f"What is {term}?" if not term.lower().startswith("what") else term
            back = f.get("full_sentence") or f"{term} {f['definition']}."
            if f.get("detail"):
                back = f"{back} ({f['detail']})"
            if not _is_near_duplicate(front, seen_fronts, thresh=0.78) and len(back) >= 20:
                seen_fronts.append(front)
                cards.append(
                    {
                        "card_key": _card_key(front),
                        "front": front,
                        "back": back[:320],
                        "citation": cit,
                    }
                )
            if len(cards) >= 8:
                break
        if len(cards) >= 8:
            break

    return {"concept_title": concept_title, "cards": cards}, citations


def _build_cheatsheet_content(
    concept_title: str,
    child_topics: list[SyllabusTopic],
    contexts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    summary_data, citations = _build_summary_content(concept_title, child_topics, contexts)
    keywords_data, _ = _build_keywords_content(concept_title, contexts)

    distinctions: list[str] = []
    bullets, table_rows = _extract_bullets_and_rows(contexts)
    for i in range(0, min(len(table_rows) - 1, 3)):
        r1 = list(table_rows[i]["row"].values())
        r2 = list(table_rows[i + 1]["row"].values())
        if len(r1) >= 2 and len(r2) >= 2:
            distinctions.append(f"{r1[0]} ({r1[1]}) vs {r2[0]} ({r2[1]})")
    for b in bullets:
        if any(k in b["text"].lower() for k in ("whereas", "unlike", "compared to", "different from", " vs ")):
            distinctions.append(b["text"][:200])

    return {
        "concept_title": concept_title,
        "one_line_summary": summary_data["definition"] or summary_data["core_idea"],
        "must_know_terms": keywords_data["terms"][:6],
        "key_distinctions": distinctions[:4],
        "exam_checklist": [p["point"] for p in keywords_data["essential_points"][:5]],
    }, citations


def _attach_review_states(
    db: Session,
    user_id: str,
    topic_id: str | None,
    content: dict[str, Any],
) -> dict[str, Any]:
    if "cards" not in content:
        return content
    keys = [c["card_key"] for c in content["cards"] if c.get("card_key")]
    if not keys:
        return content
    q = db.query(FlashcardReview).filter(FlashcardReview.user_id == user_id, FlashcardReview.card_key.in_(keys))
    if topic_id:
        q = q.filter(FlashcardReview.topic_id == topic_id)
    revs = {r.card_key: r for r in q.all()}
    enriched = []
    for c in content["cards"]:
        r = revs.get(c["card_key"])
        enriched.append(
            {
                **c,
                "confidence_label": r.confidence_label if r else "unreviewed",
                "interval_days": r.interval_days if r else 0,
                "repetitions": r.repetitions if r else 0,
                "next_review_at": r.next_review_at.isoformat() if r and r.next_review_at else None,
            }
        )
    return {**content, "cards": enriched}


def _build_mode_payload(
    mode: str,
    concept_title: str,
    child_topics: list[SyllabusTopic],
    contexts: list[dict[str, str]],
) -> tuple[dict[str, Any], list[str]]:
    if mode == "keywords":
        return _build_keywords_content(concept_title, contexts)
    if mode == "visual":
        return _build_visual_content(concept_title, child_topics, contexts)
    if mode == "flashcards":
        return _build_flashcards_content(concept_title, contexts)
    if mode == "cheatsheet":
        return _build_cheatsheet_content(concept_title, child_topics, contexts)
    return _build_summary_content(concept_title, child_topics, contexts)


def _build_revision_questions(
    concept_title: str,
    contexts: list[dict[str, str]],
    seen_q_norms: list[str],
    max_q: int = 3,
) -> list[dict[str, str]]:
    """Build concise, grounded important revision questions from extracted educational facts."""
    full_txt = "\n".join(c["text"] for c in contexts)
    facts = _extract_key_facts(full_txt, concept_title)
    out: list[dict[str, str]] = []
    for f in facts:
        term = f["term"].strip()
        defn = (f.get("full_sentence") or f["definition"]).strip()
        if len(term) < 3 or len(defn) < 20:
            continue
        q_text = f"Explain {term} and its role in {concept_title}." if term.lower() != concept_title.lower() else f"Define {term} with key characteristics."
        if _is_near_duplicate(q_text, seen_q_norms, thresh=0.78):
            continue
        seen_q_norms.append(q_text)
        cit = f.get("citation") or ""
        if not cit and contexts:
            low_defn = defn.lower()[:60]
            cit = next((c["citation"] for c in contexts if low_defn and low_defn in c["text"].lower()), contexts[0]["citation"])
        out.append(
            {
                "question": q_text,
                "answer": defn[:260],
                "citation": cit,
            }
        )
        if len(out) >= max_q:
            break
    if not out and contexts:
        bullets, _ = _extract_bullets_and_rows(contexts)
        if bullets:
            q_text = f"Summarize the key mechanism or workflow of {concept_title}."
            if not _is_near_duplicate(q_text, seen_q_norms, thresh=0.78):
                seen_q_norms.append(q_text)
                out.append(
                    {
                        "question": q_text,
                        "answer": bullets[0]["text"][:260],
                        "citation": bullets[0]["citation"],
                    }
                )
    return out


def invalidate_revision_cache(
    db: Session,
    user_id: str,
    subject_id: str | None = None,
    topic_ids: list[str] | None = None,
) -> int:
    """Invalidate cached RevisionArtifact records when materials or syllabi change."""
    q = db.query(RevisionArtifact).filter(RevisionArtifact.user_id == user_id)
    if topic_ids:
        if subject_id:
            q = q.filter((RevisionArtifact.topic_id.in_(topic_ids)) | (RevisionArtifact.subject_id == subject_id))
        else:
            q = q.filter(RevisionArtifact.topic_id.in_(topic_ids))
    elif subject_id:
        q = q.filter(RevisionArtifact.subject_id == subject_id)
    deleted = q.delete(synchronize_session=False)
    return int(deleted or 0)


def _dedupe_topic_payload(
    mode: str,
    payload: dict[str, Any],
    seen_terms: list[str],
    seen_cards: list[str],
    seen_points: list[str],
) -> dict[str, Any]:
    """Remove duplicate definitions, points, or flashcards across unit/subject topics."""
    if mode == "keywords":
        terms = []
        for t in payload.get("terms", []):
            key = f"{t.get('term', '')}"
            if key and not _is_near_duplicate(key, seen_terms, thresh=0.84):
                seen_terms.append(key)
                terms.append(t)
        pts = []
        for p in payload.get("essential_points", []):
            pt = p.get("point", "")
            if pt and not _is_near_duplicate(pt, seen_points, thresh=0.78):
                seen_points.append(pt)
                pts.append(p)
        return {**payload, "terms": terms, "essential_points": pts}
    if mode == "flashcards":
        cards = []
        for c in payload.get("cards", []):
            front = c.get("front", "")
            if front and not _is_near_duplicate(front, seen_cards, thresh=0.80):
                seen_cards.append(front)
                cards.append(c)
        return {**payload, "cards": cards}
    if mode == "cheatsheet":
        terms = []
        for t in payload.get("must_know_terms", []):
            key = f"{t.get('term', '')}"
            if key and not _is_near_duplicate(key, seen_terms, thresh=0.84):
                seen_terms.append(key)
                terms.append(t)
        chk = []
        for p in payload.get("exam_checklist", []):
            if p and not _is_near_duplicate(p, seen_points, thresh=0.78):
                seen_points.append(p)
                chk.append(p)
        return {**payload, "must_know_terms": terms, "exam_checklist": chk}
    return payload


def _build_scoped_unit_or_subject_revision(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    subject_id: str | None,
    unit_number: int | None,
    clean_doc_ids: list[str],
    scope: str,
    mode: str,
    progress_cb: Any | None = None,
) -> tuple[str, dict[str, Any], list[str], bool]:
    """Build hierarchical Unit-level or Subject-level grounded Smart Revision bundle."""
    subj = db.get(Subject, subject_id) if subject_id else None
    if subj is not None and subj.user_id != user_id:
        subj = None
    subj_name = subj.name if subj else "Selected Materials"

    latest_syl = None
    if subj is not None:
        latest_syl = (
            db.query(Syllabus)
            .filter(Syllabus.user_id == user_id, Syllabus.subject_id == subj.id)
            .order_by(Syllabus.parsed_at.desc())
            .first()
        )

    all_topics: list[SyllabusTopic] = []
    if latest_syl is not None:
        tq = db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == latest_syl.id)
        if scope == "unit" and unit_number is not None:
            tq = tq.filter(SyllabusTopic.unit_number == unit_number)
        all_topics = tq.order_by(SyllabusTopic.unit_number.asc(), SyllabusTopic.order_index.asc()).all()

    main_topics = [t for t in all_topics if t.node_level == "topic" or not t.parent_topic_id]
    children_by_parent: dict[str, list[SyllabusTopic]] = {}
    for t in all_topics:
        if t.parent_topic_id:
            children_by_parent.setdefault(t.parent_topic_id, []).append(t)

    seen_terms: list[str] = []
    seen_cards: list[str] = []
    seen_points: list[str] = []
    seen_questions: list[str] = []
    all_citations: list[str] = []
    unified_cards: list[dict[str, Any]] = []
    missing_topics: list[dict[str, Any]] = []
    units_out: list[dict[str, Any]] = []

    if scope == "unit" and unit_number is not None:
        u_title = main_topics[0].unit_title if main_topics else f"Unit {unit_number}"
        concept_title = f"{subj_name} — Unit {unit_number}: {u_title}"
    else:
        concept_title = f"{subj_name} — Complete Subject Revision"

    # Fallback when no syllabus topics exist yet (build per uploaded document in scope)
    if not main_topics:
        from app.db.models import Document

        dq = db.query(Document).filter(Document.user_id == user_id, Document.status.in_(["indexed", "completed", "approved"]))
        if clean_doc_ids:
            dq = dq.filter(Document.id.in_(clean_doc_ids))
        elif subj is not None:
            dq = dq.filter(Document.subject_id == subj.id)
        docs = dq.order_by(Document.created_at.asc()).limit(12).all()
        if not docs:
            return (
                concept_title,
                {
                    "scope": scope,
                    "concept_title": concept_title,
                    "message": f"Insufficient uploaded study materials for '{concept_title}'. Upload relevant notes or parse a syllabus first.",
                },
                [],
                True,
            )

        topic_entries: list[dict[str, Any]] = []
        for idx, doc in enumerate(docs):
            if progress_cb:
                progress_cb(round(10 + 80 * (idx + 1) / len(docs), 1), f"revising_material_{idx + 1}_of_{len(docs)}")
            chunks = (
                db.query(DocumentChunk)
                .filter(DocumentChunk.document_id == doc.id, DocumentChunk.user_id == user_id)
                .order_by(DocumentChunk.chunk_index.asc())
                .limit(8)
                .all()
            )
            ctxs = [
                {"text": _sanitize_context(ch.text_content), "citation": f"{doc.original_filename}, {build_chunk_ref_label(ch, doc.doc_format)}"}
                for ch in chunks
                if len(_sanitize_context(ch.text_content)) >= 35
            ]
            if not ctxs:
                continue
            raw_payload, cits = _build_mode_payload(mode, doc.original_filename, [], ctxs)
            payload = _dedupe_topic_payload(mode, raw_payload, seen_terms, seen_cards, seen_points)
            rev_qs = _build_revision_questions(doc.original_filename, ctxs, seen_questions, max_q=2)
            for c in cits:
                if c not in all_citations:
                    all_citations.append(c)
            if mode == "flashcards":
                for card in payload.get("cards", []):
                    unified_cards.append({**card, "topic_id": None, "topic_title": doc.original_filename, "unit_number": 1})
            topic_entries.append(
                {
                    "topic_id": None,
                    "topic_title": doc.original_filename,
                    "subtopics": [],
                    "insufficient_evidence": False,
                    "data": payload,
                    "revision_questions": rev_qs,
                    "citations": cits,
                }
            )
        if not topic_entries:
            return (
                concept_title,
                {"scope": scope, "concept_title": concept_title, "message": "No readable text chunks available in selected materials."},
                [],
                True,
            )
        units_out.append(
            {
                "unit_number": 1,
                "unit_title": f"{subj_name} Materials",
                "supported_count": len(topic_entries),
                "missing_count": 0,
                "topics": topic_entries,
            }
        )
    else:
        # Group syllabus topics by unit_number cleanly and process in batches
        by_unit: dict[int, list[SyllabusTopic]] = {}
        unit_titles: dict[int, str] = {}
        for mt in main_topics:
            by_unit.setdefault(mt.unit_number, []).append(mt)
            unit_titles.setdefault(mt.unit_number, mt.unit_title)

        total_mt = max(1, len(main_topics))
        done_mt = 0
        for u_num in sorted(by_unit.keys()):
            u_topics = by_unit[u_num]
            u_title = unit_titles.get(u_num, f"Unit {u_num}")
            topic_entries = []
            sup_cnt = 0
            miss_cnt = 0

            for mt in u_topics:
                done_mt += 1
                if progress_cb:
                    progress_cb(round(10 + 82 * done_mt / total_mt, 1), f"unit_{u_num}_topic_{done_mt}_of_{total_mt}")
                subs = children_by_parent.get(mt.id, [])
                _, _, _, ctxs = _gather_revision_contexts(
                    db,
                    vector_store,
                    user_id,
                    subject_id=subj.id if subj else subject_id,
                    topic_id=mt.id,
                    unit_number=u_num,
                    document_ids=clean_doc_ids or None,
                )
                # Strict topic guard when scoped to selected document_ids: require lexical relevance so missing units don't false-match
                if clean_doc_ids and ctxs:
                    toks = {
                        w for w in re.findall(r"[a-z0-9]+", mt.topic_title.lower())
                        if len(w) >= 4 and w not in {"introduction", "overview", "concepts", "basics", "fundamentals"}
                    }
                    if "cia" in mt.topic_title.lower():
                        toks.update({"confidentiality", "integrity", "availability"})
                    if toks:
                        ctxs = [c for c in ctxs if any(tw in c["text"].lower() for tw in toks)]

                if not ctxs or mt.material_coverage_status == "missing" and not clean_doc_ids and not any(
                    any(w in c["text"].lower() for w in re.findall(r"[a-z0-9]{4,}", mt.topic_title.lower()))
                    for c in ctxs
                ):
                    miss_cnt += 1
                    missing_topics.append({"topic_id": mt.id, "unit_number": u_num, "topic_title": mt.topic_title})
                    topic_entries.append(
                        {
                            "topic_id": mt.id,
                            "topic_title": mt.topic_title,
                            "subtopics": [s.topic_title for s in subs],
                            "insufficient_evidence": True,
                            "message": f"Insufficient uploaded study material covering '{mt.topic_title}'.",
                            "data": {},
                            "revision_questions": [],
                            "citations": [],
                        }
                    )
                    continue

                sup_cnt += 1
                raw_payload, cits = _build_mode_payload(mode, mt.topic_title, subs, ctxs)
                payload = _dedupe_topic_payload(mode, raw_payload, seen_terms, seen_cards, seen_points)
                rev_qs = _build_revision_questions(mt.topic_title, ctxs, seen_questions, max_q=2)
                for c in cits:
                    if c not in all_citations:
                        all_citations.append(c)
                if mode == "flashcards":
                    for card in payload.get("cards", []):
                        unified_cards.append(
                            {**card, "topic_id": mt.id, "topic_title": mt.topic_title, "unit_number": u_num}
                        )
                topic_entries.append(
                    {
                        "topic_id": mt.id,
                        "topic_title": mt.topic_title,
                        "subtopics": [s.topic_title for s in subs],
                        "insufficient_evidence": False,
                        "data": payload,
                        "revision_questions": rev_qs,
                        "citations": cits,
                    }
                )

            units_out.append(
                {
                    "unit_number": u_num,
                    "unit_title": u_title,
                    "supported_count": sup_cnt,
                    "missing_count": miss_cnt,
                    "topics": topic_entries,
                }
            )

    total_supported = sum(u["supported_count"] for u in units_out)
    total_topics_cnt = sum(len(u["topics"]) for u in units_out)
    insufficient_all = total_supported == 0
    content: dict[str, Any] = {
        "scope": scope,
        "concept_title": concept_title,
        "unit_number": unit_number if scope == "unit" else None,
        "stats": {
            "total_units": len(units_out),
            "total_topics": total_topics_cnt,
            "supported_topics": total_supported,
            "missing_topics_count": len(missing_topics),
            "total_flashcards": len(unified_cards),
        },
        "missing_topics": missing_topics,
        "units": units_out,
    }
    if mode == "flashcards":
        content["cards"] = unified_cards
    if insufficient_all:
        content["message"] = (
            f"No uploaded study materials support topics in '{concept_title}'. "
            "Upload relevant notes or check Material Source filters."
        )
    return concept_title, content, all_citations, insufficient_all


def generate_or_get_revision(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    subject_id: str | None = None,
    topic_id: str | None = None,
    unit_number: int | None = None,
    document_ids: list[str] | None = None,
    scope: str = "topic",
    mode: str = "summary",
    force_refresh: bool = False,
    progress_cb: Any | None = None,
) -> RevisionArtifact:
    """Return cached RevisionArtifact if present (unless force_refresh=True or document_ids scoped), or build & persist."""
    clean_doc_ids = [str(d).strip() for d in (document_ids or []) if str(d).strip()]
    eff_scope = scope if scope in {"topic", "unit", "subject"} else "topic"
    if eff_scope in {"unit", "subject"} and not topic_id:
        subj = db.get(Subject, subject_id) if subject_id else None
        subj_name = subj.name if subj and subj.user_id == user_id else "Subject"
        cache_title = f"{subj_name} [unit:{unit_number}]" if eff_scope == "unit" and unit_number is not None else f"{subj_name} [subject_scope]"
        existing_scoped_q = db.query(RevisionArtifact).filter(
            RevisionArtifact.user_id == user_id,
            RevisionArtifact.mode == mode,
            RevisionArtifact.topic_id.is_(None),
            RevisionArtifact.concept_title == cache_title,
        )
        if subject_id:
            existing_scoped_q = existing_scoped_q.filter(RevisionArtifact.subject_id == subject_id)
        existing_scoped = existing_scoped_q.order_by(RevisionArtifact.updated_at.desc()).first()
        if existing_scoped is not None and not force_refresh and not clean_doc_ids:
            return existing_scoped

        display_title, content, citations, insufficient = _build_scoped_unit_or_subject_revision(
            db=db,
            vector_store=vector_store,
            user_id=user_id,
            subject_id=subject_id,
            unit_number=unit_number,
            clean_doc_ids=clean_doc_ids,
            scope=eff_scope,
            mode=mode,
            progress_cb=progress_cb,
        )
        content["display_title"] = display_title
        now = datetime.now(timezone.utc)
        if existing_scoped is not None and not clean_doc_ids:
            existing_scoped.subject_id = subject_id
            existing_scoped.concept_title = cache_title
            existing_scoped.content_json = json.dumps(content, ensure_ascii=False)
            existing_scoped.citations_json = json.dumps(citations, ensure_ascii=False)
            existing_scoped.insufficient_evidence = insufficient
            existing_scoped.updated_at = now
            db.commit()
            db.refresh(existing_scoped)
            return existing_scoped

        art = RevisionArtifact(
            user_id=user_id,
            subject_id=subject_id,
            topic_id=None,
            mode=mode,
            concept_title=cache_title if not clean_doc_ids else f"{display_title} (Filtered)",
            content_json=json.dumps(content, ensure_ascii=False),
            citations_json=json.dumps(citations, ensure_ascii=False),
            insufficient_evidence=insufficient,
            created_at=now,
            updated_at=now,
        )
        if not clean_doc_ids:
            db.add(art)
            db.commit()
            db.refresh(art)
        else:
            # Return transient-friendly persisted response or store under filtered title cleanly
            db.add(art)
            db.commit()
            db.refresh(art)
        return art

    concept_title, topic, child_topics, contexts = _gather_revision_contexts(
        db, vector_store, user_id, subject_id, topic_id, unit_number, document_ids=clean_doc_ids or None
    )
    eff_subject_id = subject_id
    if eff_subject_id is None and topic is not None:
        syl = db.get(Syllabus, topic.syllabus_id)
        eff_subject_id = syl.subject_id if syl else None

    existing_q = db.query(RevisionArtifact).filter(
        RevisionArtifact.user_id == user_id,
        RevisionArtifact.mode == mode,
    )
    if topic_id:
        existing_q = existing_q.filter(RevisionArtifact.topic_id == topic_id)
    else:
        existing_q = existing_q.filter(RevisionArtifact.concept_title == concept_title)
    existing = existing_q.order_by(RevisionArtifact.updated_at.desc()).first()

    if existing is not None and not force_refresh and not clean_doc_ids:
        return existing

    if not contexts:
        content: dict[str, Any] = {
            "concept_title": concept_title,
            "message": f"Insufficient uploaded study materials for '{concept_title}'. Upload relevant notes first.",
        }
        citations: list[str] = []
        insufficient = True
    else:
        insufficient = False
        content, citations = _build_mode_payload(mode, concept_title, child_topics, contexts)
        rev_qs = _build_revision_questions(concept_title, contexts, [], max_q=3)
        if rev_qs:
            content["revision_questions"] = rev_qs

    now = datetime.now(timezone.utc)
    if existing is not None:
        existing.subject_id = eff_subject_id
        existing.topic_id = topic_id
        existing.concept_title = concept_title
        existing.content_json = json.dumps(content, ensure_ascii=False)
        existing.citations_json = json.dumps(citations, ensure_ascii=False)
        existing.insufficient_evidence = insufficient
        existing.updated_at = now
        db.commit()
        db.refresh(existing)
        return existing

    art = RevisionArtifact(
        user_id=user_id,
        subject_id=eff_subject_id,
        topic_id=topic_id,
        mode=mode,
        concept_title=concept_title,
        content_json=json.dumps(content, ensure_ascii=False),
        citations_json=json.dumps(citations, ensure_ascii=False),
        insufficient_evidence=insufficient,
        created_at=now,
        updated_at=now,
    )
    db.add(art)
    db.commit()
    db.refresh(art)
    return art


def record_flashcard_review(
    db: Session,
    user_id: str,
    card_key: str,
    front: str,
    back: str,
    confidence_label: str,
    topic_id: str | None = None,
    artifact_id: str | None = None,
) -> tuple[FlashcardReview, bool, str]:
    """Update SM-2 spaced repetition state and trigger adaptive planner revision task when Needs Revision.

    Strictly does NOT modify TopicMastery.mastery_score (self-reported review != assessment mastery).
    """
    now = datetime.now(timezone.utc)
    quality = 5 if confidence_label == "known" else 2

    q = db.query(FlashcardReview).filter(
        FlashcardReview.user_id == user_id,
        FlashcardReview.card_key == card_key,
    )
    if topic_id:
        q = q.filter(FlashcardReview.topic_id == topic_id)
    rev = q.first()

    if rev is None:
        rev = FlashcardReview(
            user_id=user_id,
            artifact_id=artifact_id,
            topic_id=topic_id,
            card_key=card_key,
            front=front,
            back=back,
            ease_factor=2.5,
            interval_days=1,
            repetitions=0,
        )
        db.add(rev)

    ef = float(rev.ease_factor or 2.5)
    reps = int(rev.repetitions or 0)
    interval = int(rev.interval_days or 1)

    if quality >= 4:
        if reps == 0:
            interval = 1
        elif reps == 1:
            interval = 6
        else:
            interval = max(2, round(interval * ef))
        reps += 1
        ef = max(1.3, round(ef + 0.1, 3))
    else:
        reps = 0
        interval = 1
        ef = max(1.3, round(ef - 0.3, 3))

    rev.confidence_label = confidence_label
    rev.quality_rating = quality
    rev.ease_factor = ef
    rev.interval_days = interval
    rev.repetitions = reps
    rev.next_review_at = now + timedelta(days=interval)
    rev.reviewed_at = now

    planner_task_created = False
    if confidence_label == "needs_revision" and topic_id:
        active_plan = (
            db.query(StudyPlan)
            .filter(StudyPlan.user_id == user_id)
            .order_by(StudyPlan.generated_at.desc())
            .first()
        )
        topic = db.get(SyllabusTopic, topic_id)
        if active_plan is not None and topic is not None:
            existing_rev_task = (
                db.query(StudyTask)
                .filter(
                    StudyTask.plan_id == active_plan.id,
                    StudyTask.topic_id == topic_id,
                    StudyTask.task_type == "revision",
                    StudyTask.status == "pending",
                )
                .first()
            )
            if existing_rev_task is None:
                db.add(
                    StudyTask(
                        plan_id=active_plan.id,
                        topic_id=topic_id,
                        scheduled_date=(now + timedelta(days=1)).date(),
                        duration_mins=25,
                        priority_score=0.92,
                        task_type="revision",
                        status="pending",
                        priority_explanation_json=json.dumps(
                            {
                                "trigger": "smart_revision_flashcards",
                                "reason": f"Flagged '{front[:80]}' as Needs Revision (SM-2 interval=1d, EF={ef}).",
                                "grouped_subtopics": [topic.topic_title],
                            }
                        ),
                    )
                )
                planner_task_created = True

    db.commit()
    db.refresh(rev)
    note = (
        f"Next review scheduled in {interval} day(s). Quiz mastery remains strictly assessment-driven."
        if confidence_label == "known"
        else "Flagged for revision tomorrow in Study Planner (quiz mastery unaffected until assessed)."
    )
    return rev, planner_task_created, note
