"""Phase 3 verification tests: structured quiz parser, cloud bundle, and best-checkpoint manifest."""

import json
import zipfile
from pathlib import Path

from ml_pipeline.train_flant5_lora import _is_near_duplicate, parse_quiz_structured_output


def test_parse_quiz_structured_output_valid_and_invalid():
    good = (
        "Question: Which scheduling algorithm can cause starvation? || "
        "Answer: Shortest Job First || "
        "Distractor1: Round Robin || "
        "Distractor2: First Come First Served || "
        "Distractor3: Priority Aging"
    )
    parsed = parse_quiz_structured_output(good)
    assert parsed is not None
    assert parsed["correct_answer"] == "Shortest Job First"
    assert len(parsed["distractors"]) == 3

    # Duplicate/article-equivalent or truncated distractors must fail cleanly
    assert _is_near_duplicate("the most dangerous", ["most dangerous"]) is True
    truncated = "Question: What is TCP? || Answer: Transport protocol || Distr"
    assert parse_quiz_structured_output(truncated) is None


def test_cloud_gpu_bundle_contents():
    bundle = Path("D:/StudyMateData/studymate_gpu_bundle.zip")
    assert bundle.exists()
    with zipfile.ZipFile(bundle, "r") as zf:
        names = set(zf.namelist())
    assert "ml_pipeline/__init__.py" in names
    assert "ml_pipeline/train_flant5_lora.py" in names
    assert "processed/module_b_classifier/train.jsonl" in names
    assert "processed/module_c_duplicates/train.jsonl" in names
    assert "processed/module_dh_scifact/train.jsonl" in names
    assert "processed/module_fh_qa/sciq_train.jsonl" in names
    assert "processed/module_fh_qa/squadv2_train.jsonl" in names


def test_best_models_manifest_registered():
    manifest_path = Path("D:/StudyMateData/checkpoints/best_models_manifest.json")
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = data["selected_models"]
    assert selected["A_ocr_handwritten"]["choice"] == "pretrained_microsoft/trocr-small-handwritten"
    assert selected["G_progress_tracking"]["recommended_default"] == "stage1_xgb"
    assert selected["F_quiz_gen"]["heldout_test_metrics"]["structured_valid_3_distractors"] >= 0.90
    assert Path(selected["B_classifier"]["checkpoint"]).exists()
    assert Path(selected["CDH_embeddings"]["checkpoint"]).exists()
    assert Path(selected["F_quiz_gen"]["checkpoint"]).exists()
    assert Path(selected["H_rag_qa"]["checkpoint"]).exists()
    assert "E_planner" in selected
