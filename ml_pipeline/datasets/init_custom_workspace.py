"""Initialize organized custom dataset folders and annotation templates on D:\\StudyMateData\\custom."""

from __future__ import annotations

import json
from pathlib import Path

PRIORITY_SUBJECTS = ["DAA", "CN", "WT", "EH", "OS", "DBMS", "DSA"]
CUSTOM_ROOT = Path("D:/StudyMateData/custom")


README_CONTENT = """# StudyMate Custom Academic Datasets (D:\\StudyMateData\\custom)

Drop raw files into `raw_inputs/` and run `ml_pipeline/datasets/prepare_custom_candidates.py`
to automatically extract text, segment handwritten lines, chunk materials, and generate
candidate labels in `annotation_candidates/` for lightweight manual verification.

## Directory Layout
- `raw_inputs/syllabi/` — Place official syllabus files named e.g. `DAA_syllabus.pdf`, `OS_syllabus.docx`, `CN_syllabus.txt`.
- `raw_inputs/materials/<SUBJECT>/` — Place copyright-clean/open-license/team-authored PDF, PPTX, DOCX, TXT files under `DAA`, `CN`, `WT`, `EH`, `OS`, `DBMS`, `DSA`, or `OTHER`.
- `raw_inputs/handwritten/<writer_id>/` — Place smartphone photos of handwritten CS notes (`.jpg`, `.png`) grouped by writer (`writer_1`, `writer_2`, `writer_3`, `writer_4`) to guarantee writer-disjoint splits.
- `annotation_candidates/` — Auto-generated CSV/JSONL files with candidate labels awaiting human verification (`verified: false -> true`).
- `verified/` — Verified custom splits produced after team review (never mixed with `raw_inputs`).
- `templates/` — Reference JSONL/JSON schemas for manual RAG traps & study-planning scenarios.
"""


def init_custom_folders(root: Path = CUSTOM_ROOT) -> list[str]:
    created: list[str] = []
    dirs = [
        root / "raw_inputs" / "syllabi",
        root / "raw_inputs" / "handwritten" / "writer_1",
        root / "raw_inputs" / "handwritten" / "writer_2",
        root / "raw_inputs" / "handwritten" / "writer_3",
        root / "raw_inputs" / "handwritten" / "writer_4",
        root / "annotation_candidates",
        root / "verified",
        root / "templates",
    ]
    for subj in PRIORITY_SUBJECTS + ["OTHER"]:
        dirs.append(root / "raw_inputs" / "materials" / subj)

    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        created.append(str(d))

    (root / "README.md").write_text(README_CONTENT, encoding="utf-8")

    templates = {
        "handwritten_lines_template.jsonl": {
            "sample_id": "hw_0001",
            "image_path": "D:/StudyMateData/custom/annotation_candidates/hw_lines/writer_1_page1_line01.png",
            "writer_id": "writer_1",
            "subject": "DAA",
            "candidate_ocr_text": "Master Theorem: T(n) = aT(n/b) + f(n)",
            "verified_text": "",
            "verified": False,
        },
        "syllabus_mapping_template.jsonl": {
            "triplet_id": "syl_0001",
            "syllabus_id": "OS_2026",
            "subject": "OS",
            "unit_number": 3,
            "topic_title": "Deadlock Avoidance and Banker's Algorithm",
            "doc_id": "os_notes_01",
            "chunk_id": "os_notes_01_c04",
            "chunk_text": "Banker's algorithm checks safe state before resource allocation...",
            "candidate_cosine": 0.68,
            "candidate_label": 2,
            "verified_label": None,
            "label_meaning": "0=missing/unrelated, 1=partial, 2=covered",
            "verified": False,
        },
        "duplicate_pairs_template.jsonl": {
            "pair_id": "dup_0001",
            "cluster_id": "os_deadlock_cluster",
            "text_a": "Slide text...",
            "text_b": "Paraphrased lecture notes...",
            "candidate_cosine": 0.84,
            "candidate_label": 2,
            "verified_label": None,
            "label_meaning": "0=distinct_hard_negative, 1=partial_overlap, 2=semantic_duplicate",
            "verified": False,
        },
        "unanswerable_rag_traps_template.jsonl": {
            "query_id": "trap_0001",
            "subject": "DSA",
            "question": "Explain deletion cases in a B+ Tree.",
            "retrieved_context": "AVL Trees maintain balance factor in {-1, 0, +1} via single and double rotations.",
            "answerable": False,
            "expected_response": "Relevant information not found in the uploaded resources.",
            "verified": False,
        },
        "planner_human_scenarios_template.jsonl": {
            "scenario_id": "plan_0001",
            "student_id": "pilot_student_1",
            "daily_hours_available": 3.0,
            "topics": [
                {
                    "topic_id": "CN_U3_TCP",
                    "subject": "CN",
                    "days_to_exam": 5,
                    "material_coverage_pct": 100.0,
                    "study_completion_pct": 25.0,
                    "mastery_status": "weak",
                    "mastery_score": 0.35,
                    "difficulty": 4,
                    "human_rank": 1,
                }
            ],
            "notes": "Rank 1 = highest study priority.",
            "verified": False,
        },
    }
    for fname, sample in templates.items():
        fpath = root / "templates" / fname
        if not fpath.exists():
            fpath.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")

    return created


if __name__ == "__main__":
    paths = init_custom_folders()
    print(f"Initialized {len(paths)} custom dataset directories under {CUSTOM_ROOT}")
