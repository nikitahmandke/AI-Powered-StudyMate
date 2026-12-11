"""Phase 2: Automated dataset validation, schema integrity, and zero-leakage auditor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROCESSED_ROOT = Path("D:/StudyMateData/processed")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def check_disjoint_sets(splits: dict[str, list[dict[str, Any]]], key: str) -> dict[str, Any]:
    split_sets = {name: {str(r[key]) for r in rows if key in r} for name, rows in splits.items()}
    names = list(split_sets.keys())
    overlaps: dict[str, int] = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(split_sets[a] & split_sets[b])
            if ov > 0:
                overlaps[f"{a}__vs__{b}"] = ov
    return {"checked_key": key, "overlaps": overlaps, "passed": len(overlaps) == 0}


def validate_all() -> dict[str, Any]:
    report: dict[str, Any] = {"modules": {}, "all_passed": True}

    # Module A: IAM-line
    a_dir = PROCESSED_ROOT / "module_a_iam"
    a_splits = {s: read_jsonl(a_dir / f"{s}.jsonl") for s in ("train", "validation", "test")}
    a_imgs_ok = all(Path(r["image_path"]).exists() for rows in a_splits.values() for r in rows)
    a_leak = check_disjoint_sets(a_splits, "text_hash")
    report["modules"]["A"] = {
        "counts": {k: len(v) for k, v in a_splits.items()},
        "all_images_exist": a_imgs_ok,
        "leakage_check": a_leak,
        "passed": all(len(v) > 0 for v in a_splits.values()) and a_imgs_ok and a_leak["passed"],
    }

    # Module B: Classifier
    b_dir = PROCESSED_ROOT / "module_b_classifier"
    b_splits = {s: read_jsonl(b_dir / f"{s}.jsonl") for s in ("train", "validation", "test")}
    b_leak_hash = check_disjoint_sets(b_splits, "text_hash")
    b_leak_grp = check_disjoint_sets(b_splits, "group_id")
    report["modules"]["B"] = {
        "counts": {k: len(v) for k, v in b_splits.items()},
        "leakage_checks": [b_leak_hash, b_leak_grp],
        "passed": all(len(v) > 0 for v in b_splits.values()) and b_leak_hash["passed"] and b_leak_grp["passed"],
    }

    # Module C: Duplicates (check sentence hashes h1/h2 & cluster_id)
    c_dir = PROCESSED_ROOT / "module_c_duplicates"
    c_splits = {s: read_jsonl(c_dir / f"{s}.jsonl") for s in ("train", "validation", "test")}
    c_leak_cluster = check_disjoint_sets(c_splits, "cluster_id")
    sent_sets = {
        s: {r["h1"] for r in rows} | {r["h2"] for r in rows}
        for s, rows in c_splits.items()
    }
    sent_overlaps = {
        f"{a}__vs__{b}": len(sent_sets[a] & sent_sets[b])
        for i, a in enumerate(sent_sets)
        for b in list(sent_sets)[i + 1 :]
        if len(sent_sets[a] & sent_sets[b]) > 0
    }
    report["modules"]["C"] = {
        "counts": {k: len(v) for k, v in c_splits.items()},
        "cluster_leakage": c_leak_cluster,
        "sentence_overlap": sent_overlaps,
        "passed": all(len(v) > 0 for v in c_splits.values()) and c_leak_cluster["passed"] and len(sent_overlaps) == 0,
    }

    # Module D & H: SciFact
    dh_dir = PROCESSED_ROOT / "module_dh_scifact"
    dh_splits = {s: read_jsonl(dh_dir / f"{s}.jsonl") for s in ("train", "validation", "test")}
    dh_leak_doc = check_disjoint_sets(dh_splits, "doc_id")
    dh_leak_q = check_disjoint_sets(dh_splits, "query_hash")
    report["modules"]["DH"] = {
        "counts": {k: len(v) for k, v in dh_splits.items()},
        "leakage_checks": [dh_leak_doc, dh_leak_q],
        "passed": all(len(v) > 0 for v in dh_splits.values()) and dh_leak_doc["passed"] and dh_leak_q["passed"],
    }

    # Module E: Synthetic Planner
    e_dir = PROCESSED_ROOT / "module_e_planner_synthetic"
    e_splits = {s: read_jsonl(e_dir / f"{s}.jsonl") for s in ("train", "validation", "test")}
    e_leak = check_disjoint_sets(e_splits, "student_id")
    all_syn = all(r.get("is_synthetic") is True for rows in e_splits.values() for r in rows)
    report["modules"]["E"] = {
        "counts": {k: len(v) for k, v in e_splits.items()},
        "all_tagged_synthetic": all_syn,
        "leakage_check": e_leak,
        "passed": all(len(v) > 0 for v in e_splits.values()) and all_syn and e_leak["passed"],
    }

    # Module F & H: SciQ + SQuAD v2
    fh_dir = PROCESSED_ROOT / "module_fh_qa"
    sciq_splits = {s: read_jsonl(fh_dir / f"sciq_{s}.jsonl") for s in ("train", "validation", "test")}
    squad_splits = {s: read_jsonl(fh_dir / f"squadv2_{s}.jsonl") for s in ("train", "validation", "test")}
    sciq_leak = check_disjoint_sets(sciq_splits, "context_hash")
    squad_leak = check_disjoint_sets(squad_splits, "title")
    unans_counts = {s: sum(1 for r in rows if not r["answerable"]) for s, rows in squad_splits.items()}
    report["modules"]["FH"] = {
        "sciq_counts": {k: len(v) for k, v in sciq_splits.items()},
        "squadv2_counts": {k: len(v) for k, v in squad_splits.items()},
        "squadv2_unanswerable_counts": unans_counts,
        "leakage_checks": [sciq_leak, squad_leak],
        "passed": (
            all(len(v) > 0 for v in sciq_splits.values())
            and all(len(v) > 0 for v in squad_splits.values())
            and sciq_leak["passed"]
            and squad_leak["passed"]
            and all(c > 0 for c in unans_counts.values())
        ),
    }

    # Module G: OULAD
    g_dir = PROCESSED_ROOT / "module_g_oulad"
    g_splits = {
        s: read_jsonl(g_dir / f"{s}.jsonl")
        for s in ("train", "validation", "test_seen_courses", "test_unseen_course_GGG")
    }
    g_leak = check_disjoint_sets(g_splits, "id_student")
    unseen_mods = {r["code_module"] for r in g_splits["test_unseen_course_GGG"]}
    seen_mods = {r["code_module"] for s in ("train", "validation", "test_seen_courses") for r in g_splits[s]}
    report["modules"]["G"] = {
        "counts": {k: len(v) for k, v in g_splits.items()},
        "leakage_check": g_leak,
        "unseen_course_isolated": unseen_mods == {"GGG"} and "GGG" not in seen_mods,
        "passed": all(len(v) > 0 for v in g_splits.values()) and g_leak["passed"] and "GGG" not in seen_mods,
    }

    report["all_passed"] = all(m["passed"] for m in report["modules"].values())
    out_path = PROCESSED_ROOT / "validation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = validate_all()
    print(json.dumps(res, indent=2))
    if not res["all_passed"]:
        raise SystemExit(1)
