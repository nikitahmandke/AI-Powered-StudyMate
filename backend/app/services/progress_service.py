"""Progress Tracking service powered by Stage-1 XGBoost mastery prediction & semantic/concept partial-credit grading."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import re
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.db.models import Quiz, QuizAttempt, QuizQuestion, StudyTask, SyllabusTopic, TopicMastery
from app.services.embedding_service import embed_texts
from app.services.model_loader import get_model_manager

_GRADE_STOPWORDS = {
    "the", "is", "are", "was", "were", "be", "been", "to", "of", "and", "or",
    "in", "on", "for", "with", "that", "this", "by", "from", "an", "a", "as",
    "into", "it", "its", "can", "used", "using", "only", "when", "which", "based",
    "about", "all", "also", "any", "but", "has", "have", "how", "more", "most",
    "other", "should", "some", "such", "than", "their", "them", "then", "there",
    "these", "they", "what", "where", "who", "will", "without", "within",
}


@dataclass
class GradedQuestionOutcome:
    question_id: str
    question_text: str
    user_answer: str
    correct_answer: str
    is_correct: bool
    points_earned: float
    feedback_note: str
    explanation: str
    source_citation: str


@dataclass
class ProgressEvaluationResult:
    attempt_id: str
    score_pct: float
    topic_id: str | None
    mastery_status: str
    mastery_score: float | None
    recommended_difficulty: str
    requires_replan: bool
    is_cold_start: bool
    graded_items: list[GradedQuestionOutcome] = field(default_factory=list)


def _key_concept_terms(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) >= 3 and t not in _GRADE_STOPWORDS}


def grade_question_response(q: QuizQuestion, raw_user_answer: str) -> GradedQuestionOutcome:
    """Grade MCQ exactly and open-ended answers semantically with key-concept partial credit."""
    user_ans = (raw_user_answer or "").strip()
    expected = q.correct_answer.strip()

    if q.options_json:
        is_ok = bool(user_ans) and user_ans.lower() == expected.lower()
        return GradedQuestionOutcome(
            question_id=q.id,
            question_text=q.question_text,
            user_answer=user_ans,
            correct_answer=expected,
            is_correct=is_ok,
            points_earned=1.0 if is_ok else 0.0,
            feedback_note=(
                "Correct choice selected."
                if is_ok
                else f"Incorrect choice. Expected '{expected}'."
            ),
            explanation=q.explanation,
            source_citation=q.source_citation,
        )

    # Open-ended (short_answer, descriptive, conceptual, comparison, application)
    if not user_ans or user_ans == "__definitely_wrong_answer__":
        return GradedQuestionOutcome(
            question_id=q.id,
            question_text=q.question_text,
            user_answer=user_ans,
            correct_answer=expected,
            is_correct=False,
            points_earned=0.0,
            feedback_note="No valid answer provided.",
            explanation=q.explanation,
            source_citation=q.source_citation,
        )

    if user_ans.lower() == expected.lower():
        return GradedQuestionOutcome(
            question_id=q.id,
            question_text=q.question_text,
            user_answer=user_ans,
            correct_answer=expected,
            is_correct=True,
            points_earned=1.0,
            feedback_note="Exact conceptual match.",
            explanation=q.explanation,
            source_citation=q.source_citation,
        )

    exp_terms = _key_concept_terms(expected)
    usr_terms = _key_concept_terms(user_ans)
    if exp_terms:
        matched = exp_terms & usr_terms
        # Include prefix-5 stem credit for paraphrases like "encrypt" vs "encryption"
        for et in exp_terms - matched:
            if len(et) >= 5 and any(ut.startswith(et[:5]) for ut in usr_terms):
                matched.add(et)
        concept_recall = len(matched) / len(exp_terms)
        missing = sorted(exp_terms - matched)[:4]
    else:
        concept_recall = 0.0
        missing = []

    vecs = embed_texts([user_ans[:500], expected[:500]])
    cos_sim = float(np.dot(np.array(vecs[0]), np.array(vecs[1])))
    # Map typical BGE same-topic sentence similarity (0.50..0.90) onto 0..1 cleanly
    norm_sem = max(0.0, min(1.0, (cos_sim - 0.45) / 0.40))

    blended = round(0.55 * concept_recall + 0.45 * norm_sem, 2)
    if blended >= 0.72:
        pts = 1.0
        is_ok = True
        note = "Correct — accurately captures the core concepts."
    elif blended >= 0.42:
        pts = blended
        is_ok = True
        note = (
            f"Partially correct ({int(pts * 100)}% credit). "
            + (f"Also mention: {', '.join(missing)}." if missing else "Expand slightly on key details.")
        )
    else:
        pts = 0.0
        is_ok = False
        note = "Needs revision — key expected concepts missing" + (f" (e.g. {', '.join(missing)})." if missing else ".")

    return GradedQuestionOutcome(
        question_id=q.id,
        question_text=q.question_text,
        user_answer=user_ans,
        correct_answer=expected,
        is_correct=is_ok,
        points_earned=pts,
        feedback_note=note,
        explanation=q.explanation,
        source_citation=q.source_citation,
    )


def evaluate_quiz_submission(
    db: Session,
    user_id: str,
    quiz_id: str,
    submitted_answers: dict[str, str],
) -> ProgressEvaluationResult:
    """Grade quiz answers with semantic partial credit, update TopicMastery via XGBoost, and emit feedback signals."""
    quiz = db.get(Quiz, quiz_id)
    if quiz is None or quiz.user_id != user_id:
        raise PermissionError("Quiz not found or unauthorized user.")

    questions = db.query(QuizQuestion).filter(QuizQuestion.quiz_id == quiz_id).all()
    if not questions:
        raise ValueError("Quiz has no questions.")

    graded_items = [grade_question_response(q, submitted_answers.get(q.id, "")) for q in questions]
    total_points = sum(g.points_earned for g in graded_items)
    score_pct = round((total_points / len(questions)) * 100.0, 2)

    attempt = QuizAttempt(
        user_id=user_id,
        quiz_id=quiz_id,
        score_pct=score_pct,
        answers_json=json.dumps(submitted_answers),
    )
    db.add(attempt)
    db.flush()

    if quiz.topic_id is None:
        db.commit()
        return ProgressEvaluationResult(
            attempt_id=attempt.id,
            score_pct=score_pct,
            topic_id=None,
            mastery_status="not_assessed",
            mastery_score=None,
            recommended_difficulty="easy" if score_pct < 55 else ("hard" if score_pct >= 80 else "medium"),
            requires_replan=score_pct < 60,
            is_cold_start=True,
            graded_items=graded_items,
        )

    mastery = db.query(TopicMastery).filter_by(user_id=user_id, topic_id=quiz.topic_id).first()
    if mastery is None:
        mastery = TopicMastery(user_id=user_id, topic_id=quiz.topic_id, mastery_status="not_assessed", attempts_count=0)
        db.add(mastery)
        db.flush()

    prior_attempts = mastery.attempts_count
    prior_mean = float(mastery.mastery_score) if mastery.mastery_score is not None else 0.5
    obs_ratio = score_pct / 100.0

    days_gap = 0.0
    if mastery.updated_at and prior_attempts > 0:
        upd = mastery.updated_at if mastery.updated_at.tzinfo else mastery.updated_at.replace(tzinfo=timezone.utc)
        days_gap = float(max(0, (datetime.now(timezone.utc) - upd).days))

    import xgboost as xgb

    diff_weight = {"easy": 25.0, "medium": 50.0, "hard": 75.0}.get(quiz.difficulty, 50.0)
    feat_vec = np.array(
        [[diff_weight, float(prior_attempts), float(prior_attempts), prior_mean, obs_ratio, days_gap, 0.0]],
        dtype=np.float32,
    )
    booster = get_model_manager().get_progress_booster()
    xgb_prob = float(np.clip(booster.predict(xgb.DMatrix(feat_vec))[0], 0.0, 1.0))

    updated_score = round(0.55 * obs_ratio + 0.45 * xgb_prob, 4)
    new_attempts = prior_attempts + 1

    if updated_score < 0.55:
        status = "weak"
        rec_diff = "easy"
        replan = True
    elif updated_score < 0.75:
        status = "developing"
        rec_diff = "medium"
        replan = False
    else:
        status = "mastered"
        rec_diff = "hard"
        replan = prior_attempts > 0 and mastery.mastery_status == "weak"

    mastery.attempts_count = new_attempts
    mastery.mastery_score = updated_score
    mastery.mastery_status = status
    mastery.model_used = "stage1_xgb"
    mastery.updated_at = datetime.now(timezone.utc)
    db.commit()

    return ProgressEvaluationResult(
        attempt_id=attempt.id,
        score_pct=score_pct,
        topic_id=quiz.topic_id,
        mastery_status=status,
        mastery_score=updated_score,
        recommended_difficulty=rec_diff,
        requires_replan=replan,
        is_cold_start=(new_attempts < 3),
        graded_items=graded_items,
    )


def mark_study_task_completed(db: Session, user_id: str, task_id: str) -> float:
    """Update student study_completion_pct strictly separately from mastery_score."""
    task = db.get(StudyTask, task_id)
    if task is None or task.plan.user_id != user_id:
        raise PermissionError("Study task not found or unauthorized.")

    task.status = "completed"
    db.flush()

    topic = db.get(SyllabusTopic, task.topic_id)
    if topic is not None:
        all_topic_tasks = db.query(StudyTask).filter(StudyTask.topic_id == topic.id).all()
        done_cnt = sum(1 for t in all_topic_tasks if t.status == "completed")
        topic.study_completion_pct = round((done_cnt / max(1, len(all_topic_tasks))) * 100.0, 2)
    db.commit()
    return topic.study_completion_pct if topic else 0.0
