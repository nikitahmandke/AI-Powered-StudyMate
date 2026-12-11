"""LangGraph 5-agent cyclic orchestration with SqliteSaver persistent memory and HITL interrupts."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agents.nodes import (
    dup_confirm_hitl_node,
    material_extract_dup_node,
    material_index_node,
    progress_tracking_node,
    quiz_generation_node,
    study_planner_node,
    syllabus_mapping_node,
)
from app.agents.state import StudyMateState
from app.core.config import get_settings


def _entry_router(
    state: StudyMateState,
) -> Literal["material_extract_dup", "syllabus_mapping_agent", "study_planner_agent", "progress_tracking_agent"]:
    wf = state.get("workflow_type", "ingestion")
    if wf == "assessment_feedback":
        return "progress_tracking_agent"
    if wf == "syllabus_replan":
        return "syllabus_mapping_agent"
    if wf == "manual_replan":
        return "study_planner_agent"
    return "material_extract_dup"


def _route_after_extract_dup(state: StudyMateState) -> Literal["dup_confirm_hitl", "material_index", "__end__"]:
    if state.get("hop_count", 0) >= state.get("max_hops", 10) or state.get("error_message"):
        return END
    dup = state.get("duplicate_result") or {}
    if dup.get("status") in {"exact", "semantic", "partial"} and not dup.get("user_decision"):
        return "dup_confirm_hitl"
    if dup.get("user_decision") == "discard":
        return END
    return "material_index"


def _route_after_hitl(state: StudyMateState) -> Literal["material_index", "__end__"]:
    dup = state.get("duplicate_result") or {}
    if dup.get("user_decision") == "discard":
        return END
    return "material_index"


def _route_after_index(state: StudyMateState) -> Literal["syllabus_mapping_agent", "__end__"]:
    if state.get("hop_count", 0) >= state.get("max_hops", 10) or state.get("error_message"):
        return END
    return "syllabus_mapping_agent"


def _route_after_syllabus(state: StudyMateState) -> Literal["study_planner_agent", "__end__"]:
    if state.get("hop_count", 0) >= state.get("max_hops", 10) or state.get("error_message"):
        return END
    cov = state.get("coverage_event") or {}
    delta = abs(cov.get("new_coverage_pct", 0.0) - cov.get("previous_coverage_pct", 0.0))
    if delta >= 5.0 or cov.get("unlocked_topic_ids"):
        return "study_planner_agent"
    return END


def _route_after_planner(state: StudyMateState) -> Literal["quiz_generation_agent", "__end__"]:
    if state.get("hop_count", 0) >= state.get("max_hops", 10):
        return END
    if state.get("auto_generate_quiz") and state.get("workflow_type") != "assessment_feedback" and state.get("quiz_request"):
        return "quiz_generation_agent"
    return END


def _route_after_progress(state: StudyMateState) -> list[str]:
    if state.get("hop_count", 0) >= state.get("max_hops", 10) or state.get("error_message"):
        return [END]
    mastery = state.get("mastery_event") or {}
    next_nodes: list[str] = ["quiz_generation_agent"]
    if mastery.get("requires_replan") or mastery.get("mastery_status") == "weak":
        next_nodes.append("study_planner_agent")
    return next_nodes


def build_studymate_graph(checkpointer=None):
    """Compile the collaborating 5-agent StudyMate LangGraph StateGraph."""
    builder = StateGraph(StudyMateState)
    builder.add_node("material_extract_dup", material_extract_dup_node)
    builder.add_node("dup_confirm_hitl", dup_confirm_hitl_node)
    builder.add_node("material_index", material_index_node)
    builder.add_node("syllabus_mapping_agent", syllabus_mapping_node)
    builder.add_node("study_planner_agent", study_planner_node)
    builder.add_node("quiz_generation_agent", quiz_generation_node)
    builder.add_node("progress_tracking_agent", progress_tracking_node)

    builder.add_conditional_edges(START, _entry_router)
    builder.add_conditional_edges("material_extract_dup", _route_after_extract_dup)
    builder.add_conditional_edges("dup_confirm_hitl", _route_after_hitl)
    builder.add_conditional_edges("material_index", _route_after_index)
    builder.add_conditional_edges("syllabus_mapping_agent", _route_after_syllabus)
    builder.add_conditional_edges("study_planner_agent", _route_after_planner)
    builder.add_conditional_edges(
        "progress_tracking_agent",
        _route_after_progress,
        {
            "quiz_generation_agent": "quiz_generation_agent",
            "study_planner_agent": "study_planner_agent",
            END: END,
        },
    )
    builder.add_edge("quiz_generation_agent", END)

    return builder.compile(checkpointer=checkpointer)


def default_checkpoint_conn_str() -> str:
    ckpt_path = get_settings().data_root / "langgraph_checkpoints.db"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    return str(ckpt_path)


def invoke_studymate_workflow(
    initial_state: StudyMateState,
    thread_id: str,
    db=None,
    vector_store=None,
    checkpoint_db_path: str | None = None,
) -> dict[str, Any]:
    """Execute a StudyMate multi-agent workflow with persistent SqliteSaver memory."""
    conn_str = checkpoint_db_path or default_checkpoint_conn_str()
    with SqliteSaver.from_conn_string(conn_str) as saver:
        graph = build_studymate_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": thread_id, "db": db, "vector_store": vector_store}}
        result = graph.invoke(initial_state, config=cfg)
        state_snap = graph.get_state({"configurable": {"thread_id": thread_id}})
        return {"state": result, "interrupted": bool(state_snap.next), "next_nodes": list(state_snap.next)}


def resume_studymate_workflow(
    thread_id: str,
    decision: str,
    db=None,
    vector_store=None,
    checkpoint_db_path: str | None = None,
) -> dict[str, Any]:
    """Resume an interrupted LangGraph HITL workflow (e.g., duplicate confirmation)."""
    conn_str = checkpoint_db_path or default_checkpoint_conn_str()
    with SqliteSaver.from_conn_string(conn_str) as saver:
        graph = build_studymate_graph(checkpointer=saver)
        cfg = {"configurable": {"thread_id": thread_id, "db": db, "vector_store": vector_store}}
        result = graph.invoke(Command(resume={"decision": decision}), config=cfg)
        state_snap = graph.get_state({"configurable": {"thread_id": thread_id}})
        return {"state": result, "interrupted": bool(state_snap.next), "next_nodes": list(state_snap.next)}
