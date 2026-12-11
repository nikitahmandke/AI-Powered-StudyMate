"""Shared LangGraph state and inter-agent event contracts for StudyMate."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict
from pydantic import BaseModel, Field


class DuplicateCheckResult(BaseModel):
    status: Literal["none", "exact", "semantic", "partial"] = "none"
    matched_doc_ids: list[str] = Field(default_factory=list)
    max_similarity: float = 0.0
    user_decision: Literal["pending", "keep", "merge", "discard"] | None = None


class TopicCoverageEvent(BaseModel):
    syllabus_id: str
    previous_coverage_pct: float
    new_coverage_pct: float
    unlocked_topic_ids: list[str] = Field(default_factory=list)
    missing_topic_ids: list[str] = Field(default_factory=list)


class MasteryUpdateEvent(BaseModel):
    topic_id: str | None = None
    mastery_status: Literal["not_assessed", "weak", "developing", "mastered"]
    mastery_score: float | None = None
    recommended_difficulty: Literal["easy", "medium", "hard"] = "medium"
    requires_replan: bool = False


class StudyMateState(TypedDict, total=False):
    """JSON-serializable shared state flowing across all 5 collaborating StudyMate agents."""

    user_id: str
    thread_id: str
    workflow_type: Literal["ingestion", "assessment_feedback", "syllabus_replan", "manual_replan"]

    # Ingestion inputs
    file_path: str
    original_filename: str
    subject_id: str | None
    syllabus_id: str | None
    prefer_handwritten: bool
    ocr_mode: str
    page_start: int | None
    page_end: int | None
    daily_hours: float
    horizon_days: int
    unit_numbers: list[int] | None
    auto_generate_quiz: bool

    # Assessment submission inputs
    quiz_id: str
    submitted_answers: dict[str, str]

    # Agent 1 -> Agent 2
    document_id: str
    chunk_ids: list[str]
    duplicate_result: dict[str, Any]
    organization_result: dict[str, Any]

    # Agent 2 -> Agent 3
    coverage_event: dict[str, Any]

    # Agent 5 -> Agent 3 & Agent 4
    mastery_event: dict[str, Any]

    # Agent 3 & Agent 4 outputs
    plan_updated: bool
    plan_summary: dict[str, Any]
    quiz_request: dict[str, Any]
    generated_quiz: dict[str, Any]

    # Explicit agent-to-agent collaboration log, bounded execution, and error recovery
    inter_agent_messages: Annotated[list[dict[str, Any]], operator.add]
    hop_count: Annotated[int, operator.add]
    max_hops: int
    agent_trace: Annotated[list[dict[str, Any]], operator.add]
    error_message: str | None
