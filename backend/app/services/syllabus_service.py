"""Dynamic arbitrary-subject hierarchical syllabus parsing, subject/unit matching, and cached coverage mapping."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.db.chroma_client import StudyMateVectorStore
from app.db.models import (
    DocumentChunk,
    FlashcardReview,
    Quiz,
    RevisionArtifact,
    StudyTask,
    Subject,
    Syllabus,
    SyllabusTopic,
    TopicMapping,
    TopicMastery,
)
from app.services.doc_processor import extract_document
from app.services.embedding_service import embed_texts
from app.services.file_validator import validate_document_file


@dataclass
class ParsedTopicSpec:
    unit_number: int
    unit_title: str
    topic_title: str
    node_level: str = "topic"  # topic | subtopic
    subtopics: list[str] = field(default_factory=list)
    study_hours_est: float = 1.0


@dataclass
class SyllabusCoverageReport:
    syllabus_id: str
    subject_id: str
    source_filename: str
    material_coverage_pct: float
    covered_count: int
    partial_count: int
    missing_count: int
    cached: bool = False
    topics: list[dict[str, Any]] = field(default_factory=list)


UNIT_PATTERN = re.compile(
    r"^(?:UNIT|MODULE|CHAPTER)\s*[-:\.]?\s*(\d+|[IVXLCDM]+)\b\s*[:.\-\u2013\u2014]?\s*(.*)$",
    flags=re.IGNORECASE,
)

_HOURS_SPLIT_RE = re.compile(
    r"(?:\(\s*\d+(?:\.\d+)?\s*(?:hours?|hrs?|lectures?|l)\s*\)|\[\s*\d+\s*(?:hours?|hrs?|l)\s*\])",
    flags=re.IGNORECASE,
)

_PRE_UNIT_BOILERPLATE_RE = re.compile(
    r"^(?:syllabus\s+template|ff\s*no|md\s*\*{2,}|credits?\s*:|teaching\s+scheme|"
    r"prerequisites?\s*:?|course\s+objectives?\s*:?|course\s+outcomes?\s*:?|"
    r"section\s*\d+\s*:\s*topics|examination\s+scheme|evaluation\s+scheme)",
    flags=re.IGNORECASE,
)

_POST_UNIT_STOP_RE = re.compile(
    r"^(?:software\s+required\s*:?|list\s+of\s+(?:tutorials?|experiments?|practicals?|course\s+projects?|"
    r"seminar\s+topics?|home\s+assignments?|design-based|case\s+study|blog-based|survey-based)|"
    r"tutorials?\s*:?$|course\s+projects?\s*:?$|seminar\s+topics?\s*:?$|"
    r"home\s+assignment\s+topics?\s*:?$|co-?po\s*map|co\s+attainment|weights\s+for\s+attainment|"
    r"text\s*books?\s*:?$|reference\s*books?\s*:?$|for\s+moocs|suggested\s+reading|learning\s+resources)",
    flags=re.IGNORECASE,
)

_GENERIC_SYLLABUS_WORDS = {
    "security", "system", "systems", "concept", "concepts", "overview", "basics",
    "fundamental", "fundamentals", "introduction", "issue", "issues", "method", "methods",
    "technique", "techniques", "tool", "tools", "management", "analysis", "framework",
    "best", "practice", "practices", "principle", "principles", "testing",
    "attack", "attacks", "type", "types", "chapter", "unit", "module", "using", "based",
    "level", "data", "network", "networks", "information", "file", "access", "directory",
    "control", "controls", "report", "writing", "rating",
}

_ACRONYM_EXPANSIONS: dict[str, list[str]] = {
    "cia": ["confidentiality", "integrity", "availability"],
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
    "http": ["hypertext transfer protocol"],
    "https": ["http secure", "tls", "ssl"],
    "wpa": ["wi fi protected access", "wifi"],
    "vapt": ["vulnerability assessment penetration testing"],
    "siem": ["security information event management"],
    "dfa": ["deterministic finite automata"],
    "nfa": ["nondeterministic finite automata"],
    "cpu": ["central processing unit"],
    "dbms": ["database management system"],
}


def _roman_to_int(val: str, fallback: int) -> int:
    rom = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    s = val.upper()
    if s.isdigit():
        return int(s)
    total = 0
    prev = 0
    for ch in reversed(s):
        if ch not in rom:
            return fallback
        v = rom[ch]
        total += -v if v < prev else v
        prev = v
    return total if total > 0 else fallback


def _extract_raw_syllabus_text(file_path: Path, source_filename: str) -> str:
    """Extract paragraph-preserving raw syllabus text (special-casing DOCX paragraphs over chunker units)."""
    vinfo = validate_document_file(file_path, source_filename)
    if vinfo.doc_format == "docx":
        from docx import Document as DocxDoc

        doc = DocxDoc(file_path)
        paras = [re.sub(r"\s+\t\s*", "\t", p.text.strip()) for p in doc.paragraphs if p.text and p.text.strip()]
        if paras:
            return "\n".join(paras)
    extracted = extract_document(file_path, vinfo.doc_format)
    return "\n".join(u.text for u in extracted.units)


def _smart_split_topics(topic_blob: str) -> list[str]:
    """Split comma/semicolon-separated syllabus items cleanly while merging stray parens/fragments."""
    cleaned = _HOURS_SPLIT_RE.sub(" ", topic_blob)
    cleaned = re.sub(r"\(\s*Concept\s+Only\s*\)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \t;,-")
    if not cleaned:
        return []

    raw_parts = re.split(r";|,(?![^(]*\))", cleaned)
    items: list[str] = []
    for part in raw_parts:
        s = re.sub(r"\s+", " ", part).strip(" -•*\t.")
        if not s:
            continue
        # Merge dangling acronym like ", (XSS)" or single qualifier like ", Edition" onto previous item
        if re.match(r"^\([A-Za-z0-9/\-]{2,12}\)$", s) and items:
            items[-1] = f"{items[-1]} {s}"
            continue
        if s.lower() in {"edition", "etc", "concept only"} and items:
            continue
        if len(s) < 2:
            continue
        items.append(s[:220])
    return items


def _clean_unit_title(raw_title: str, unit_num: int) -> str:
    t = _HOURS_SPLIT_RE.sub("", raw_title)
    t = re.sub(r"\s+", " ", t).strip(" :-–—\t.")
    return (t or f"Unit {unit_num}")[:150]


def _extract_inline_unit_and_body(rest: str, unit_num: int) -> tuple[str, str]:
    """Separate unit title from inline comma-separated topic body after hours or tab separators."""
    hours_matches = list(_HOURS_SPLIT_RE.finditer(rest))
    if hours_matches:
        title_part = rest[: hours_matches[0].start()].strip()
        # Start body after all consecutive leading hours markers like "(6 Hours)\t(6 Hours) ..."
        last_end = hours_matches[0].end()
        for m in hours_matches[1:]:
            between = rest[last_end : m.start()].strip()
            if not between:
                last_end = m.end()
            else:
                break
        body_part = rest[last_end:].strip()
        return _clean_unit_title(title_part, unit_num), body_part

    if "\t" in rest:
        left, right = rest.split("\t", 1)
        if right.strip():
            return _clean_unit_title(left, unit_num), right.strip()

    # Check pattern "Unit 1: Topic Title: sub1, sub2, sub3" (longer than 75 chars with >=2 commas)
    if len(rest) > 75 and rest.count(",") >= 2 and ":" in rest[:65]:
        left, right = rest.split(":", 1)
        if len(left.strip()) >= 4 and len(right.strip()) >= 15:
            return _clean_unit_title(left, unit_num), right.strip()

    return _clean_unit_title(rest, unit_num), ""


def _build_group_or_topics(body_line: str, unit_num: int, unit_title: str, hours_hint: float) -> list[ParsedTopicSpec]:
    """Turn a cleaned syllabus body line into grouped Main Topic (+ optional subtopics) or direct Main Topics."""
    out: list[ParsedTopicSpec] = []
    # Pattern: "Group Heading: sub1, sub2, sub3" (e.g., "Web Security: HTTP/HTTPS, OWASP Top 10, ...")
    colon_m = re.match(r"^([A-Za-z][A-Za-z0-9 &/\-]{2,60}):\s+(.+)$", body_line)
    if colon_m:
        grp_title = colon_m.group(1).strip()
        subs = _smart_split_topics(colon_m.group(2))
        if len(subs) >= 2:
            out.append(
                ParsedTopicSpec(
                    unit_number=unit_num,
                    unit_title=unit_title,
                    topic_title=grp_title[:220],
                    node_level="topic",
                    subtopics=subs,
                    study_hours_est=hours_hint,
                )
            )
            return out

    items = _smart_split_topics(body_line)
    if not items:
        return out

    # Avoid emitting 1 huge unsplit sentence unless short
    for it in items:
        out.append(
            ParsedTopicSpec(
                unit_number=unit_num,
                unit_title=unit_title,
                topic_title=it,
                node_level="topic",
                subtopics=[],
                study_hours_est=round(max(0.5, hours_hint / max(1, len(items))), 2),
            )
        )
    return out


def parse_syllabus_hierarchy(raw_text: str) -> list[ParsedTopicSpec]:
    """Parse arbitrary syllabus text into structured Unit -> Main Topic -> Subtopic tree cleanly."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    has_explicit_units = any(UNIT_PATTERN.match(ln.strip(" -•*\t")) for ln in lines)

    specs: list[ParsedTopicSpec] = []
    cur_unit_num = 1
    cur_unit_title = "Unit 1"
    cur_unit_hours = 5.0
    in_units_section = not has_explicit_units

    for raw_line in lines:
        line = raw_line.strip(" -•*\t")
        if len(line) < 4:
            continue

        # Stop when reaching Tutorials / Textbooks / Projects / Assignments after parsing units
        if in_units_section and has_explicit_units and _POST_UNIT_STOP_RE.match(line):
            break

        m = UNIT_PATTERN.match(line)
        if m:
            in_units_section = True
            cur_unit_num = _roman_to_int(m.group(1), cur_unit_num + 1 if specs else 1)
            hrs_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?)", line, flags=re.IGNORECASE)
            cur_unit_hours = float(hrs_m.group(1)) if hrs_m else 5.0

            unit_title, inline_body = _extract_inline_unit_and_body(m.group(2).strip(), cur_unit_num)
            cur_unit_title = unit_title
            if inline_body:
                specs.extend(_build_group_or_topics(inline_body, cur_unit_num, cur_unit_title, cur_unit_hours))
            continue

        if has_explicit_units and not in_units_section:
            # Skip pre-unit boilerplate like FF No., Credits, Prerequisites, Course Objectives/Outcomes
            continue

        if _PRE_UNIT_BOILERPLATE_RE.match(line) or line.lower().startswith("http"):
            continue

        # Drop Bloom outcome lines accidentally sitting inside block
        if re.search(r"\(\s*L\d+\s*[–\-]\s*[A-Za-z]+\s*\)\s*$", line):
            continue

        specs.extend(_build_group_or_topics(line, cur_unit_num, cur_unit_title, cur_unit_hours))

    return specs


def parse_syllabus_text(raw_text: str) -> list[ParsedTopicSpec]:
    """Backwards-compatible entry returning parsed hierarchical topic specs."""
    return parse_syllabus_hierarchy(raw_text)


def _persist_parsed_specs(
    db: Session,
    user_id: str,
    syllabus: Syllabus,
    topic_specs: list[ParsedTopicSpec],
) -> None:
    """Persist Unit -> Main Topic -> Subtopic tree and unassessed TopicMastery rows."""
    order_counter = 0
    for spec in topic_specs:
        order_counter += 1
        parent = SyllabusTopic(
            syllabus_id=syllabus.id,
            parent_topic_id=None,
            node_level="topic",
            order_index=order_counter,
            unit_number=spec.unit_number,
            unit_title=spec.unit_title,
            topic_title=spec.topic_title,
            study_hours_est=spec.study_hours_est,
            material_coverage_status="missing",
            material_coverage_score=0.0,
            study_completion_pct=0.0,
        )
        db.add(parent)
        db.flush()

        db.add(
            TopicMastery(
                user_id=user_id,
                topic_id=parent.id,
                mastery_status="not_assessed",
                mastery_score=None,
                attempts_count=0,
                model_used="none",
            )
        )

        if spec.subtopics:
            sub_hours = round(max(0.5, spec.study_hours_est / len(spec.subtopics)), 2)
            for sub_title in spec.subtopics:
                order_counter += 1
                child = SyllabusTopic(
                    syllabus_id=syllabus.id,
                    parent_topic_id=parent.id,
                    node_level="subtopic",
                    order_index=order_counter,
                    unit_number=spec.unit_number,
                    unit_title=spec.unit_title,
                    topic_title=sub_title,
                    study_hours_est=sub_hours,
                    material_coverage_status="missing",
                    material_coverage_score=0.0,
                    study_completion_pct=0.0,
                )
                db.add(child)
                db.flush()
                db.add(
                    TopicMastery(
                        user_id=user_id,
                        topic_id=child.id,
                        mastery_status="not_assessed",
                        mastery_score=None,
                        attempts_count=0,
                        model_used="none",
                    )
                )


def _norm_topic_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _match_existing_topic(
    new_unit: int,
    new_title: str,
    old_pool: list[SyllabusTopic],
    used_ids: set[str],
) -> SyllabusTopic | None:
    """Match a newly parsed topic to an existing topic to preserve stable IDs, mastery, and completion."""
    nk = _norm_topic_key(new_title)
    if not nk:
        return None
    best: SyllabusTopic | None = None
    best_score = 0.0
    for old in old_pool:
        if old.id in used_ids:
            continue
        ok = _norm_topic_key(old.topic_title)
        if nk == ok and old.unit_number == new_unit:
            return old
        sim = SequenceMatcher(None, nk, ok).ratio()
        if old.unit_number == new_unit and sim >= 0.86 and sim > best_score:
            best = old
            best_score = sim
        elif nk == ok and best is None:
            best = old
            best_score = 0.92
    return best


def preview_syllabus_for_subject(
    db: Session,
    user_id: str,
    subject_id: str,
    source_filename: str,
    raw_text: str | None = None,
    file_path: Path | None = None,
) -> dict[str, Any]:
    """Parse syllabus text/file into a Unit->Topic->Subtopic preview without modifying database state."""
    subj = db.get(Subject, subject_id)
    if subj is None or subj.user_id != user_id:
        raise PermissionError("Subject not found or unauthorized.")

    if raw_text is None:
        if file_path is None:
            raise ValueError("Either raw_text or file_path must be provided.")
        raw_text = _extract_raw_syllabus_text(file_path, source_filename)

    topic_specs = parse_syllabus_hierarchy(raw_text)
    if not topic_specs:
        raise ValueError("No syllabus topics could be parsed from the uploaded syllabus.")

    latest_syl = (
        db.query(Syllabus)
        .filter(Syllabus.user_id == user_id, Syllabus.subject_id == subject_id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    old_topics = (
        db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == latest_syl.id).all()
        if latest_syl is not None
        else []
    )
    used_ids: set[str] = set()
    preserved = 0
    new_cnt = 0
    units_map: dict[int, dict[str, Any]] = {}
    total_sub = 0

    for spec in topic_specs:
        m_main = _match_existing_topic(spec.unit_number, spec.topic_title, old_topics, used_ids)
        if m_main is not None:
            used_ids.add(m_main.id)
            preserved += 1
        else:
            new_cnt += 1
        sub_items: list[dict[str, Any]] = []
        for sub_t in spec.subtopics:
            total_sub += 1
            m_sub = _match_existing_topic(spec.unit_number, sub_t, old_topics, used_ids)
            if m_sub is not None:
                used_ids.add(m_sub.id)
                preserved += 1
            else:
                new_cnt += 1
            sub_items.append({"topic_title": sub_t, "preserved": m_sub is not None})

        u_entry = units_map.setdefault(
            spec.unit_number,
            {"unit_number": spec.unit_number, "unit_title": spec.unit_title, "topics": []},
        )
        u_entry["topics"].append(
            {
                "topic_title": spec.topic_title,
                "preserved": m_main is not None,
                "subtopics": sub_items,
            }
        )

    return {
        "subject_id": subject_id,
        "source_filename": source_filename,
        "has_existing_syllabus": latest_syl is not None,
        "total_main_topics": len(topic_specs),
        "total_subtopics": total_sub,
        "preserved_topics_count": preserved,
        "new_topics_count": new_cnt,
        "removed_topics_count": max(0, len(old_topics) - len(used_ids)),
        "units": [units_map[u] for u in sorted(units_map.keys())],
    }


def create_syllabus_for_subject(
    db: Session,
    user_id: str,
    subject_id: str,
    source_filename: str,
    raw_text: str | None = None,
    file_path: Path | None = None,
    replace_existing: bool = True,
) -> Syllabus:
    """Create or replace a hierarchical Syllabus tree while preserving matching topic IDs & student progress."""
    subj = db.get(Subject, subject_id)
    if subj is None or subj.user_id != user_id:
        raise PermissionError("Subject not found or unauthorized.")

    if raw_text is None:
        if file_path is None:
            raise ValueError("Either raw_text or file_path must be provided.")
        raw_text = _extract_raw_syllabus_text(file_path, source_filename)

    topic_specs = parse_syllabus_hierarchy(raw_text)
    if not topic_specs:
        raise ValueError("No syllabus topics could be parsed from the uploaded syllabus.")

    latest_syl = (
        db.query(Syllabus)
        .filter(Syllabus.user_id == user_id, Syllabus.subject_id == subject_id)
        .order_by(Syllabus.parsed_at.desc())
        .first()
    )
    if latest_syl is not None and replace_existing:
        old_topics = (
            db.query(SyllabusTopic)
            .filter(SyllabusTopic.syllabus_id == latest_syl.id)
            .order_by(SyllabusTopic.order_index.asc())
            .all()
        )
        used_ids: set[str] = set()
        order_counter = 0

        for spec in topic_specs:
            order_counter += 1
            matched_parent = _match_existing_topic(spec.unit_number, spec.topic_title, old_topics, used_ids)
            if matched_parent is not None:
                used_ids.add(matched_parent.id)
                matched_parent.parent_topic_id = None
                matched_parent.node_level = "topic"
                matched_parent.order_index = order_counter
                matched_parent.unit_number = spec.unit_number
                matched_parent.unit_title = spec.unit_title
                matched_parent.topic_title = spec.topic_title
                matched_parent.study_hours_est = spec.study_hours_est
                parent_row = matched_parent
            else:
                parent_row = SyllabusTopic(
                    syllabus_id=latest_syl.id,
                    parent_topic_id=None,
                    node_level="topic",
                    order_index=order_counter,
                    unit_number=spec.unit_number,
                    unit_title=spec.unit_title,
                    topic_title=spec.topic_title,
                    study_hours_est=spec.study_hours_est,
                    material_coverage_status="missing",
                    material_coverage_score=0.0,
                    study_completion_pct=0.0,
                )
                db.add(parent_row)
                db.flush()
                db.add(
                    TopicMastery(
                        user_id=user_id,
                        topic_id=parent_row.id,
                        mastery_status="not_assessed",
                        mastery_score=None,
                        attempts_count=0,
                        model_used="none",
                    )
                )

            if spec.subtopics:
                sub_hours = round(max(0.5, spec.study_hours_est / len(spec.subtopics)), 2)
                for sub_title in spec.subtopics:
                    order_counter += 1
                    matched_child = _match_existing_topic(spec.unit_number, sub_title, old_topics, used_ids)
                    if matched_child is not None:
                        used_ids.add(matched_child.id)
                        matched_child.parent_topic_id = parent_row.id
                        matched_child.node_level = "subtopic"
                        matched_child.order_index = order_counter
                        matched_child.unit_number = spec.unit_number
                        matched_child.unit_title = spec.unit_title
                        matched_child.topic_title = sub_title
                        matched_child.study_hours_est = sub_hours
                    else:
                        child = SyllabusTopic(
                            syllabus_id=latest_syl.id,
                            parent_topic_id=parent_row.id,
                            node_level="subtopic",
                            order_index=order_counter,
                            unit_number=spec.unit_number,
                            unit_title=spec.unit_title,
                            topic_title=sub_title,
                            study_hours_est=sub_hours,
                            material_coverage_status="missing",
                            material_coverage_score=0.0,
                            study_completion_pct=0.0,
                        )
                        db.add(child)
                        db.flush()
                        db.add(
                            TopicMastery(
                                user_id=user_id,
                                topic_id=child.id,
                                mastery_status="not_assessed",
                                mastery_score=None,
                                attempts_count=0,
                                model_used="none",
                            )
                        )

        removed_ids = [t.id for t in old_topics if t.id not in used_ids]
        if removed_ids:
            db.query(Quiz).filter(Quiz.topic_id.in_(removed_ids)).update({"topic_id": None}, synchronize_session=False)
            db.query(FlashcardReview).filter(FlashcardReview.topic_id.in_(removed_ids)).update(
                {"topic_id": None}, synchronize_session=False
            )
            db.query(StudyTask).filter(StudyTask.topic_id.in_(removed_ids)).delete(synchronize_session=False)
            db.query(TopicMapping).filter(TopicMapping.topic_id.in_(removed_ids)).delete(synchronize_session=False)
            db.query(TopicMastery).filter(TopicMastery.topic_id.in_(removed_ids)).delete(synchronize_session=False)
            db.query(SyllabusTopic).filter(SyllabusTopic.id.in_(removed_ids)).delete(synchronize_session=False)

        db.query(RevisionArtifact).filter(
            RevisionArtifact.user_id == user_id,
            RevisionArtifact.subject_id == subject_id,
        ).delete(synchronize_session=False)

        latest_syl.source_filename = source_filename
        latest_syl.raw_text = raw_text
        latest_syl.coverage_dirty = True
        latest_syl.parsed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(latest_syl)
        return latest_syl

    syllabus = Syllabus(
        user_id=user_id,
        subject_id=subject_id,
        source_filename=source_filename,
        raw_text=raw_text,
        material_coverage_pct=0.0,
        coverage_dirty=True,
    )
    db.add(syllabus)
    db.flush()

    _persist_parsed_specs(db, user_id, syllabus, topic_specs)
    db.commit()
    db.refresh(syllabus)
    return syllabus


def reparse_existing_syllabus(
    db: Session,
    user_id: str,
    syllabus_id: str,
    raw_text_override: str | None = None,
    fallback_file_path: Path | None = None,
) -> Syllabus:
    """Re-parse an existing Syllabus in-place using the clean hierarchical parser while preserving subject & quizzes."""
    syllabus = db.get(Syllabus, syllabus_id)
    if syllabus is None or syllabus.user_id != user_id:
        raise PermissionError("Syllabus not found or unauthorized.")

    src_text = raw_text_override or syllabus.raw_text
    if not src_text and fallback_file_path is not None and fallback_file_path.exists():
        src_text = _extract_raw_syllabus_text(fallback_file_path, syllabus.source_filename)
    if not src_text:
        raise ValueError("Original syllabus text or file is required for re-parsing.")

    topic_specs = parse_syllabus_hierarchy(src_text)
    if not topic_specs:
        raise ValueError("Re-parsing produced zero topics.")

    old_topics = db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == syllabus.id).all()
    old_topic_ids = [t.id for t in old_topics]
    if old_topic_ids:
        db.query(Quiz).filter(Quiz.topic_id.in_(old_topic_ids)).update({"topic_id": None}, synchronize_session=False)
        db.query(StudyTask).filter(StudyTask.topic_id.in_(old_topic_ids)).delete(synchronize_session=False)
        db.query(TopicMapping).filter(TopicMapping.topic_id.in_(old_topic_ids)).delete(synchronize_session=False)
        db.query(TopicMastery).filter(TopicMastery.topic_id.in_(old_topic_ids)).delete(synchronize_session=False)
        db.query(SyllabusTopic).filter(SyllabusTopic.syllabus_id == syllabus.id).delete(synchronize_session=False)
        db.flush()

    syllabus.raw_text = src_text
    syllabus.coverage_dirty = True
    syllabus.parsed_at = datetime.now(timezone.utc)
    _persist_parsed_specs(db, user_id, syllabus, topic_specs)
    db.commit()
    db.refresh(syllabus)
    return syllabus


def identify_subject_and_unit(
    db: Session,
    user_id: str,
    sample_text: str,
) -> dict[str, Any]:
    """Dynamically match a document to the user's subjects & syllabus units using BGE-small."""
    subjects = db.query(Subject).filter(Subject.user_id == user_id).all()
    if not subjects:
        return {"subject_id": None, "subject_code": None, "unit_title": None, "similarity": 0.0}

    topics = (
        db.query(SyllabusTopic, Syllabus.subject_id)
        .join(Syllabus, SyllabusTopic.syllabus_id == Syllabus.id)
        .filter(Syllabus.user_id == user_id)
        .all()
    )

    candidate_descs: list[str] = []
    candidate_meta: list[dict[str, Any]] = []
    for s in subjects:
        candidate_descs.append(f"{s.code} {s.name}")
        candidate_meta.append({"subject_id": s.id, "subject_code": s.code, "unit_title": None})
    for t, sid in topics:
        subj_obj = next((s for s in subjects if s.id == sid), None)
        scode = subj_obj.code if subj_obj else ""
        candidate_descs.append(f"{scode} {t.unit_title}: {t.topic_title}")
        candidate_meta.append({"subject_id": sid, "subject_code": scode, "unit_title": t.unit_title})

    vecs = embed_texts([sample_text[:1000], *candidate_descs])
    doc_vec = np.array(vecs[0])
    cand_mat = np.array(vecs[1:])
    sims = cand_mat @ doc_vec
    best_i = int(np.argmax(sims))
    best_meta = candidate_meta[best_i]
    return {**best_meta, "similarity": round(float(sims[best_i]), 4)}


def _distinctive_terms(topic_title: str) -> tuple[list[str], list[str]]:
    """Extract normalized distinctive topic tokens and acronym expansions for evidence gating."""
    clean = re.sub(r"[^A-Za-z0-9/\s\-]", " ", topic_title.lower())
    raw_toks = [t for t in re.split(r"[\s/\-]+", clean) if len(t) >= 2]
    core = [t for t in raw_toks if t not in _GENERIC_SYLLABUS_WORDS and len(t) >= 3]
    if not core:
        core = [t for t in raw_toks if len(t) >= 3] or raw_toks

    expansions: list[str] = []
    for tok in raw_toks:
        if tok in _ACRONYM_EXPANSIONS:
            expansions.extend(_ACRONYM_EXPANSIONS[tok])
    return list(dict.fromkeys(core)), list(dict.fromkeys(expansions))


def _topic_lexical_evidence(topic_title: str, chunk_text: str) -> tuple[float, int, bool]:
    """Compute distinctive token recall, distinctive hits count, and exact phrase match inside chunk."""
    low_chunk = chunk_text.lower()
    chunk_words = set(re.findall(r"[a-z0-9]+", low_chunk))
    core, expansions = _distinctive_terms(topic_title)
    if not core:
        return 0.0, 0, False

    phrase_clean = re.sub(r"\([^)]*\)", "", topic_title).strip().lower()
    exact_phrase = len(phrase_clean) >= 5 and phrase_clean in low_chunk

    hits = sum(1 for t in core if t in chunk_words or (len(t) >= 5 and any(cw.startswith(t[:5]) for cw in chunk_words)))
    exp_hit = any(all(w in chunk_words for w in exp.split()) for exp in expansions)
    if exp_hit:
        hits = max(hits, len(core))
        exact_phrase = True

    recall = hits / len(core)
    return recall, hits, exact_phrase


def _unit_alignment_adjustment(unit_number: int, unit_title: str, meta: dict[str, Any], chunk_text: str) -> float:
    """Gentle structural unit consistency signal (+0.04 align, -0.05 explicit mismatch across numbered units)."""
    fname = str(meta.get("source_filename", "")).lower()
    m_doc_unit = re.search(r"unit[_\-\s]*(\d+|[ivx]+)", fname)
    if m_doc_unit:
        doc_u = _roman_to_int(m_doc_unit.group(1), -1)
        if doc_u > 0:
            if doc_u == unit_number:
                return 0.04
            # Explicit Unit N material matching against a topic in a DIFFERENT unit gets mild penalty
            return -0.05

    u_terms = [w for w in re.findall(r"[a-z0-9]{4,}", unit_title.lower()) if w not in _GENERIC_SYLLABUS_WORDS]
    if u_terms and any(t in chunk_text.lower() for t in u_terms):
        return 0.02
    return 0.0


def map_syllabus_coverage(
    db: Session,
    vector_store: StudyMateVectorStore,
    user_id: str,
    syllabus_id: str,
    tau_mid: float = 0.48,
    tau_high: float = 0.62,
    scope_to_subject: bool = False,
) -> SyllabusCoverageReport:
    """Map user's chunks onto hierarchical syllabus nodes via multi-signal scoring and aggregate without double counting."""
    syllabus = db.get(Syllabus, syllabus_id)
    if syllabus is None or syllabus.user_id != user_id:
        raise PermissionError("Syllabus not found or unauthorized.")

    topics = (
        db.query(SyllabusTopic)
        .filter(SyllabusTopic.syllabus_id == syllabus_id)
        .order_by(SyllabusTopic.unit_number, SyllabusTopic.order_index, SyllabusTopic.id)
        .all()
    )
    if not topics:
        return SyllabusCoverageReport(syllabus_id, syllabus.subject_id, syllabus.source_filename, 0.0, 0, 0, 0, False, [])

    topic_ids = [t.id for t in topics]

    children_by_parent: dict[str, list[SyllabusTopic]] = {}
    for t in topics:
        if t.parent_topic_id:
            children_by_parent.setdefault(t.parent_topic_id, []).append(t)

    # Embed leaf topics cleanly (parents with children will aggregate from their children)
    leaf_topics = [t for t in topics if t.id not in children_by_parent]
    leaf_specs = [
        (t.id, t.topic_title, t.unit_number, t.unit_title)
        for t in leaf_topics
    ]
    subj_id_val = syllabus.subject_id
    user_chunks = db.query(DocumentChunk.id, DocumentChunk.chroma_id).filter(DocumentChunk.user_id == user_id).all()
    chroma_to_sql = {cid: sql_id for sql_id, cid in user_chunks}

    # Release SQLite read snapshot before CPU embedding & ChromaDB queries so concurrent requests never hit database locks
    db.rollback()

    query_texts = [f"{title} ({u_title})" for _, title, _, u_title in leaf_specs]
    leaf_embs = embed_texts(query_texts)

    computed_leaf_results: dict[str, tuple[str, float, list[dict[str, Any]], list[dict[str, Any]]]] = {}

    for (t_id, t_title, u_num, u_title), emb in zip(leaf_specs, leaf_embs):
        res = vector_store.query_user_chunks(
            user_id=user_id,
            query_embedding=emb,
            n_results=8,
            subject_id=subj_id_val if scope_to_subject else None,
        )
        cids = res.get("ids", [[]])[0]
        dists = res.get("distances", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]

        scored_hits: list[dict[str, Any]] = []
        for cid, dist, txt, meta in zip(cids, dists, docs, metas):
            dense_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            lex_recall, lex_hits, exact_phrase = _topic_lexical_evidence(t_title, txt)
            unit_adj = _unit_alignment_adjustment(u_num, u_title, meta, txt)
            core_terms, _ = _distinctive_terms(t_title)
            title_words = [w for w in re.findall(r"[a-z0-9]{3,}", t_title.lower())]

            hybrid = max(0.0, min(1.0, round(0.65 * dense_sim + 0.35 * lex_recall + unit_adj, 4)))
            # Multi-signal distinctive evidence check:
            # For multi-word concepts (e.g. "Directory Traversal", "SQL Injection"), require ALL core terms (or exact phrase)
            # unless dense semantic similarity is unambiguously strong (>= 0.68).
            full_compound_match = (len(core_terms) >= 2 and lex_hits >= len(core_terms)) or exact_phrase
            single_term_match = len(core_terms) == 1 and lex_hits == 1 and (len(title_words) <= 2 or dense_sim >= 0.50)
            has_specific_evidence = (
                full_compound_match
                or (single_term_match and dense_sim >= 0.45)
                or (dense_sim >= 0.68)
            )
            scored_hits.append(
                {
                    "chroma_id": cid,
                    "score": hybrid,
                    "dense": round(dense_sim, 4),
                    "lex_recall": round(lex_recall, 4),
                    "exact": exact_phrase,
                    "cross_unit_mismatch": unit_adj < 0,
                    "specific_ok": has_specific_evidence,
                    "meta": meta,
                }
            )

        scored_hits.sort(key=lambda h: (1 if h["specific_ok"] else 0, h["score"]), reverse=True)
        valid_hits = [h for h in scored_hits if h["specific_ok"]]
        top_score = valid_hits[0]["score"] if valid_hits else (scored_hits[0]["score"] * 0.6 if scored_hits else 0.0)
        high_hits = [h for h in valid_hits if h["score"] >= tau_high or (h["exact"] and h["dense"] >= 0.48)]
        mid_hits = [h for h in valid_hits if h["score"] >= tau_mid]

        # If ALL supporting chunks explicitly come from a DIFFERENT numbered unit (e.g. Unit 1/2 slides briefly mentioning a Unit 5 term),
        # mark as 'partial' rather than falsely claiming the later unit is fully 'covered'.
        all_cross_unit = bool(valid_hits) and all(h["cross_unit_mismatch"] for h in (high_hits or mid_hits))

        if all_cross_unit:
            status = "partial" if (high_hits or mid_hits) else "missing"
        elif len(high_hits) >= 2 or (high_hits and (high_hits[0]["exact"] or high_hits[0]["score"] >= tau_high + 0.04)):
            status = "covered"
        elif len(mid_hits) >= 1 or len(high_hits) == 1:
            status = "partial"
        else:
            status = "missing"

        evidences: list[dict[str, Any]] = []
        mapping_rows: list[dict[str, Any]] = []
        seen_ev_keys: set[tuple[str, str]] = set()
        for hit in (high_hits + mid_hits):
            if len(evidences) >= 3:
                break
            fn = str(hit["meta"].get("source_filename", "Material"))
            rl = str(hit["meta"].get("ref_label", ""))
            sql_chunk_id = chroma_to_sql.get(hit["chroma_id"])
            if sql_chunk_id and (fn, rl) not in seen_ev_keys:
                mapping_rows.append({"chunk_id": sql_chunk_id, "score": hit["score"], "status": status})
            if (fn, rl) not in seen_ev_keys:
                seen_ev_keys.add((fn, rl))
                evidences.append(
                    {
                        "doc_id": str(hit["meta"].get("doc_id", "")),
                        "filename": fn,
                        "ref_label": rl,
                        "score": hit["score"],
                        "doc_format": hit["meta"].get("doc_format"),
                        "page_number": hit["meta"].get("page_number"),
                        "source_url": hit["meta"].get("source_url"),
                        "start_sec": hit["meta"].get("start_sec"),
                    }
                )
        computed_leaf_results[t_id] = (status, round(min(1.0, top_score), 4), evidences, mapping_rows)

    # Re-fetch ORM objects inside a short atomic SQLite write transaction
    syllabus = db.get(Syllabus, syllabus_id)
    topics = (
        db.query(SyllabusTopic)
        .filter(SyllabusTopic.syllabus_id == syllabus_id)
        .order_by(SyllabusTopic.unit_number, SyllabusTopic.order_index, SyllabusTopic.id)
        .all()
    )
    children_by_parent = {}
    for t in topics:
        if t.parent_topic_id:
            children_by_parent.setdefault(t.parent_topic_id, []).append(t)
    leaf_topics = [t for t in topics if t.id not in children_by_parent]

    db.query(TopicMapping).filter(TopicMapping.topic_id.in_(topic_ids)).delete(synchronize_session=False)

    evidences_by_id: dict[str, list[dict[str, Any]]] = {}
    for topic in leaf_topics:
        status, capped_score, evidences, mapping_rows = computed_leaf_results[topic.id]
        topic.material_coverage_status = status
        topic.material_coverage_score = capped_score
        topic.mapping_evidence_json = json.dumps(evidences, ensure_ascii=False)
        evidences_by_id[topic.id] = evidences
        for mr in mapping_rows:
            db.add(
                TopicMapping(
                    topic_id=topic.id,
                    chunk_id=mr["chunk_id"],
                    similarity_score=mr["score"],
                    mapping_status=mr["status"],
                )
            )

    # Roll up parent topic coverage strictly from children (no double-counting in totals)
    for parent_id, kids in children_by_parent.items():
        parent_topic = next((t for t in topics if t.id == parent_id), None)
        if parent_topic is None or not kids:
            continue
        avg_score = round(sum(k.material_coverage_score for k in kids) / len(kids), 4)
        c_cnt = sum(1 for k in kids if k.material_coverage_status == "covered")
        p_cnt = sum(1 for k in kids if k.material_coverage_status == "partial")
        if c_cnt == len(kids) or (c_cnt >= max(1, int(0.7 * len(kids))) and avg_score >= tau_high):
            p_status = "covered"
        elif c_cnt + p_cnt > 0:
            p_status = "partial"
        else:
            p_status = "missing"
        parent_topic.material_coverage_status = p_status
        parent_topic.material_coverage_score = avg_score
        # Aggregate up to 3 distinct supporting files/slides from children
        agg_ev: list[dict[str, Any]] = []
        seen_k: set[tuple[str, str]] = set()
        for k in kids:
            for ev in evidences_by_id.get(k.id, []):
                key = (ev["filename"], ev["ref_label"])
                if key not in seen_k:
                    seen_k.add(key)
                    agg_ev.append(ev)
                if len(agg_ev) >= 3:
                    break
            if len(agg_ev) >= 3:
                break
        parent_topic.mapping_evidence_json = json.dumps(agg_ev, ensure_ascii=False)

    # Calculate coverage breakdown over assessable leaf topics (no double-counting!)
    covered_cnt = sum(1 for t in leaf_topics if t.material_coverage_status == "covered")
    partial_cnt = sum(1 for t in leaf_topics if t.material_coverage_status == "partial")
    missing_cnt = sum(1 for t in leaf_topics if t.material_coverage_status == "missing")
    total_leaves = max(1, len(leaf_topics))
    overall_pct = round(((covered_cnt + 0.5 * partial_cnt) / total_leaves) * 100.0, 2)

    syllabus.material_coverage_pct = overall_pct
    syllabus.coverage_dirty = False
    syllabus.coverage_cached_at = datetime.now(timezone.utc)
    db.commit()

    return get_cached_coverage_report(db, user_id, syllabus_id, mark_cached=False)


def get_cached_coverage_report(
    db: Session,
    user_id: str,
    syllabus_id: str,
    mark_cached: bool = True,
) -> SyllabusCoverageReport:
    """Return persisted coverage breakdown from SQLite without recomputing BGE embeddings."""
    syllabus = db.get(Syllabus, syllabus_id)
    if syllabus is None or syllabus.user_id != user_id:
        raise PermissionError("Syllabus not found or unauthorized.")

    topics = (
        db.query(SyllabusTopic)
        .filter(SyllabusTopic.syllabus_id == syllabus_id)
        .order_by(SyllabusTopic.unit_number.asc(), SyllabusTopic.order_index.asc(), SyllabusTopic.id.asc())
        .all()
    )
    parent_ids = {t.parent_topic_id for t in topics if t.parent_topic_id}
    leaf_topics = [t for t in topics if t.id not in parent_ids]
    covered_cnt = sum(1 for t in leaf_topics if t.material_coverage_status == "covered")
    partial_cnt = sum(1 for t in leaf_topics if t.material_coverage_status == "partial")
    missing_cnt = sum(1 for t in leaf_topics if t.material_coverage_status == "missing")

    summaries: list[dict[str, Any]] = []
    for t in topics:
        evs = []
        if t.mapping_evidence_json:
            try:
                evs = json.loads(t.mapping_evidence_json)
            except json.JSONDecodeError:
                evs = []
        summaries.append(
            {
                "topic_id": t.id,
                "parent_topic_id": t.parent_topic_id,
                "node_level": t.node_level,
                "order_index": t.order_index,
                "unit_number": t.unit_number,
                "unit_title": t.unit_title,
                "topic_title": t.topic_title,
                "coverage_status": t.material_coverage_status,
                "coverage_score": t.material_coverage_score,
                "evidence": evs,
            }
        )

    return SyllabusCoverageReport(
        syllabus_id=syllabus.id,
        subject_id=syllabus.subject_id,
        source_filename=syllabus.source_filename,
        material_coverage_pct=syllabus.material_coverage_pct,
        covered_count=covered_cnt,
        partial_count=partial_cnt,
        missing_count=missing_cnt,
        cached=mark_cached,
        topics=summaries,
    )


def update_syllabus_topic(
    db: Session,
    user_id: str,
    subject_id: str,
    topic_id: str,
    topic_title: str | None = None,
    unit_number: int | None = None,
    unit_title: str | None = None,
    parent_topic_id: str | None = None,
) -> SyllabusTopic:
    """Edit/rename/reorganize a parsed syllabus topic cleanly without losing existing quiz/mapping links."""
    topic = db.get(SyllabusTopic, topic_id)
    if topic is None or topic.syllabus.user_id != user_id or topic.syllabus.subject_id != subject_id:
        raise PermissionError("Syllabus topic not found or unauthorized.")

    if topic_title is not None:
        topic.topic_title = topic_title.strip()[:255]
    if unit_number is not None:
        topic.unit_number = unit_number
    if unit_title is not None:
        topic.unit_title = unit_title.strip()[:255]
    if parent_topic_id is not None:
        if parent_topic_id == "":
            topic.parent_topic_id = None
            topic.node_level = "topic"
        elif parent_topic_id != topic.id:
            parent = db.get(SyllabusTopic, parent_topic_id)
            if parent is None or parent.syllabus_id != topic.syllabus_id:
                raise ValueError("Invalid parent topic.")
            topic.parent_topic_id = parent.id
            topic.node_level = "subtopic"
            topic.unit_number = parent.unit_number
            topic.unit_title = parent.unit_title

    topic.syllabus.coverage_dirty = True
    db.commit()
    db.refresh(topic)
    return topic


def merge_syllabus_topics(
    db: Session,
    user_id: str,
    subject_id: str,
    source_topic_id: str,
    target_topic_id: str,
) -> SyllabusTopic:
    """Merge an overly fragmented topic into target_topic_id, migrating children, mappings, quizzes, and tasks."""
    if source_topic_id == target_topic_id:
        raise ValueError("Cannot merge a topic into itself.")
    src = db.get(SyllabusTopic, source_topic_id)
    dst = db.get(SyllabusTopic, target_topic_id)
    if (
        src is None
        or dst is None
        or src.syllabus.user_id != user_id
        or src.syllabus_id != dst.syllabus_id
        or src.syllabus.subject_id != subject_id
    ):
        raise PermissionError("Topics not found or unauthorized.")

    db.query(SyllabusTopic).filter(SyllabusTopic.parent_topic_id == src.id).update({"parent_topic_id": dst.id})
    db.query(Quiz).filter(Quiz.topic_id == src.id).update({"topic_id": dst.id})
    db.query(StudyTask).filter(StudyTask.topic_id == src.id).update({"topic_id": dst.id})
    db.query(TopicMapping).filter(TopicMapping.topic_id == src.id).update({"topic_id": dst.id})
    db.delete(src)
    dst.syllabus.coverage_dirty = True
    db.commit()
    db.refresh(dst)
    return dst


def delete_syllabus_topic(db: Session, user_id: str, subject_id: str, topic_id: str) -> None:
    """Remove an erroneous admin/noise syllabus topic and mark syllabus coverage dirty."""
    topic = db.get(SyllabusTopic, topic_id)
    if topic is None or topic.syllabus.user_id != user_id or topic.syllabus.subject_id != subject_id:
        raise PermissionError("Syllabus topic not found or unauthorized.")
    syl = topic.syllabus
    db.delete(topic)
    syl.coverage_dirty = True
    db.commit()
