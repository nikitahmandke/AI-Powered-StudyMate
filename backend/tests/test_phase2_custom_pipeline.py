"""Phase 2 tests for automated custom dataset extraction and candidate-labeling helpers."""

from pathlib import Path
from docx import Document as DocxDocument
from pptx import Presentation

from ml_pipeline.datasets.prepare_custom_candidates import extract_chunks_from_file, parse_syllabus_lines


def test_extract_chunks_formats_and_refs(tmp_path: Path):
    # PPTX test
    pptx_path = tmp_path / "CN_slides.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "TCP Congestion Control"
    slide.placeholders[1].text = "Slow start, congestion avoidance, fast retransmit and recovery algorithms in computer networks. " * 4
    prs.save(pptx_path)

    pptx_chunks = extract_chunks_from_file(pptx_path, subject="CN")
    assert len(pptx_chunks) >= 1
    assert pptx_chunks[0]["ref_label"] == "Slide 1"

    # DOCX test
    docx_path = tmp_path / "OS_notes.docx"
    d = DocxDocument()
    d.add_heading("Deadlock Avoidance", level=1)
    d.add_paragraph("Banker's algorithm tests resource allocation safety before granting requests to processes. " * 4)
    d.save(docx_path)

    docx_chunks = extract_chunks_from_file(docx_path, subject="OS")
    assert len(docx_chunks) >= 1
    assert docx_chunks[0]["ref_label"] == "Sec. Deadlock Avoidance"


def test_parse_syllabus_lines(tmp_path: Path):
    syl = tmp_path / "DAA_syllabus.txt"
    syl.write_text(
        "Unit 1: Asymptotic Analysis\n"
        "Master Theorem and Recurrence Relations\n"
        "Amortized Analysis\n"
        "Unit 2: Greedy and Dynamic Programming\n"
        "Dijkstra Shortest Path\n"
        "0/1 Knapsack Problem\n",
        encoding="utf-8",
    )
    topics = parse_syllabus_lines(syl)
    assert len(topics) == 4
    assert topics[0]["subject"] == "DAA"
    assert topics[0]["unit_number"] == 1
    assert topics[2]["unit_number"] == 2
