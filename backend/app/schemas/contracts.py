"""Core Pydantic v2 API contracts enforcing separated learning metrics, auth, jobs, and citations."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    database_backend: str
    sqlite_journal_mode: str
    chroma_collection: str
    tesseract_configured: bool
    tesseract_available: bool
    ml_data_root: str
    ml_cache_root: str


class TopicMetricsSummary(BaseModel):
    """Strictly separates Material Coverage, Study Completion, and Student Mastery."""

    topic_id: str
    topic_title: str
    material_coverage_status: Literal["covered", "partial", "missing"]
    material_coverage_pct: float = Field(ge=0.0, le=100.0)
    study_completion_pct: float = Field(ge=0.0, le=100.0)
    mastery_status: Literal["not_assessed", "weak", "developing", "mastered"] = "not_assessed"
    mastery_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class CitationRef(BaseModel):
    doc_id: str
    source_filename: str
    doc_format: Literal[
        "pdf",
        "pptx",
        "docx",
        "txt",
        "image",
        "handwritten",
        "youtube",
        "audio",
        "video",
        "transcript",
    ]
    reference_label: str  # e.g., "p. 12", "Slide 7", "Sec. 3.2", "@ 04:15"
    snippet: str
    verified: bool = False
    page_number: Optional[int] = None
    source_url: Optional[str] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    timestamp_link: Optional[str] = None
    source_modality: Optional[str] = None


class RAGAnswerResponse(BaseModel):
    answer: str
    abstained: bool
    ai_generated: bool = True
    citations: list[CitationRef] = Field(default_factory=list)
    retrieval_max_score: float = 0.0
    timestamp: datetime


# ---------- Phase 7 Auth Schemas ----------


_EMAIL_RE_DESC = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


class UserRegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255, pattern=_EMAIL_RE_DESC)
    password: str = Field(min_length=8, max_length=64)
    full_name: str = Field(min_length=2, max_length=150)
    consent_accepted: bool = True

    @field_validator("email")
    @classmethod
    def _norm_email(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("full_name")
    @classmethod
    def _clean_name(cls, v: str) -> str:
        s = v.strip()
        if len(s) < 2:
            raise ValueError("full_name must contain at least 2 non-whitespace characters.")
        return s


class UserLoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=255, pattern=_EMAIL_RE_DESC)
    password: str = Field(min_length=1, max_length=64)

    @field_validator("email")
    @classmethod
    def _norm_email(cls, v: str) -> str:
        return v.strip().lower()


class UserProfileResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    full_name: str
    consent_accepted_at: Optional[datetime] = None
    created_at: datetime


class UserProfileUpdateRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=150)
    email: str = Field(min_length=5, max_length=255, pattern=_EMAIL_RE_DESC)

    @field_validator("email")
    @classmethod
    def _norm_email(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("full_name")
    @classmethod
    def _clean_name(cls, v: str) -> str:
        s = v.strip()
        if len(s) < 2:
            raise ValueError("full_name must contain at least 2 non-whitespace characters.")
        return s


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(min_length=1, max_length=64)
    new_password: str = Field(min_length=8, max_length=64)
    confirm_password: str = Field(min_length=8, max_length=64)


class ChangePasswordResponse(BaseModel):
    status: str = "password_changed"
    sessions_revoked: bool = True
    detail: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in_seconds: int
    user: UserProfileResponse


class SSETicketRequest(BaseModel):
    job_id: str = Field(min_length=8, max_length=64)


class SSETicketResponse(BaseModel):
    ticket: str
    expires_in_seconds: int


# ---------- Subjects & Syllabi ----------


class SubjectCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=150)
    code: str = Field(min_length=1, max_length=32)
    exam_date: Optional[date] = None
    daily_hours_pref: Optional[float] = Field(default=None, ge=0.5, le=16.0)
    notes: Optional[str] = Field(default=None, max_length=2000)

    @field_validator("code")
    @classmethod
    def _norm_code(cls, v: str) -> str:
        s = v.strip().upper()
        if not s:
            raise ValueError("Subject code cannot be blank.")
        return s


class SubjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=2, max_length=150)
    code: Optional[str] = Field(default=None, min_length=1, max_length=32)
    exam_date: Optional[date] = None
    clear_exam_date: bool = False
    daily_hours_pref: Optional[float] = Field(default=None, ge=0.5, le=16.0)
    notes: Optional[str] = Field(default=None, max_length=2000)
    is_archived: Optional[bool] = None

    @field_validator("code")
    @classmethod
    def _norm_code_opt(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        s = v.strip().upper()
        if not s:
            raise ValueError("Subject code cannot be blank.")
        return s


class SubjectImpactResponse(BaseModel):
    subject_id: str
    subject_name: str
    documents_count: int = 0
    syllabi_count: int = 0
    topics_count: int = 0
    study_tasks_count: int = 0
    quizzes_count: int = 0
    revision_artifacts_count: int = 0
    chat_sessions_count: int = 0
    mastery_records_count: int = 0


class SubjectDeleteResponse(BaseModel):
    deleted_subject_id: str
    delete_materials: bool
    affected_documents: int = 0
    deleted_documents: int = 0
    reassigned_unassigned_documents: int = 0


class SubjectResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    code: str
    exam_date: Optional[date] = None
    daily_hours_pref: Optional[float] = None
    notes: Optional[str] = None
    is_archived: bool = False
    created_at: datetime
    latest_syllabus_id: Optional[str] = None
    material_coverage_pct: float = 0.0
    topic_count: int = 0


class SyllabusPreviewUnit(BaseModel):
    unit_number: int
    unit_title: str
    topics: list[dict[str, Any]] = Field(default_factory=list)


class SyllabusPreviewResponse(BaseModel):
    subject_id: str
    source_filename: str
    has_existing_syllabus: bool = False
    total_main_topics: int = 0
    total_subtopics: int = 0
    preserved_topics_count: int = 0
    new_topics_count: int = 0
    removed_topics_count: int = 0
    units: list[SyllabusPreviewUnit] = Field(default_factory=list)


class SyllabusTextUploadRequest(BaseModel):
    source_filename: str = Field(default="syllabus.txt", min_length=1, max_length=255)
    raw_text: str = Field(min_length=10, max_length=200_000)


class SupportingEvidenceRef(BaseModel):
    doc_id: str = ""
    filename: str
    ref_label: str
    score: float = 0.0
    doc_format: Optional[str] = None
    page_number: Optional[int] = None
    source_url: Optional[str] = None
    start_sec: Optional[float] = None


class SyllabusTopicDetail(BaseModel):
    topic_id: str
    parent_topic_id: Optional[str] = None
    node_level: Literal["topic", "subtopic"] = "topic"
    order_index: int = 0
    unit_number: int
    unit_title: str
    topic_title: str
    material_coverage_status: Literal["covered", "partial", "missing"]
    material_coverage_score: float
    study_completion_pct: float
    mastery_status: Literal["not_assessed", "weak", "developing", "mastered"] = "not_assessed"
    mastery_score: Optional[float] = None
    attempts_count: int = 0
    is_cold_start: bool = True
    evidence: list[SupportingEvidenceRef] = Field(default_factory=list)


class SyllabusUnitGroup(BaseModel):
    unit_number: int
    unit_title: str
    topic_count: int
    subtopic_count: int = 0
    coverage_pct: float
    completion_pct: float
    mastery_summary: str
    topics: list[SyllabusTopicDetail] = Field(default_factory=list)


class SyllabusCoverageResponse(BaseModel):
    syllabus_id: str
    subject_id: str
    source_filename: str = ""
    material_coverage_pct: float
    covered_count: int
    partial_count: int
    missing_count: int
    cached: bool = False
    units: list[SyllabusUnitGroup] = Field(default_factory=list)
    topics: list[SyllabusTopicDetail] = Field(default_factory=list)


class SyllabusTopicUpdateRequest(BaseModel):
    topic_title: Optional[str] = Field(default=None, min_length=2, max_length=255)
    unit_number: Optional[int] = Field(default=None, ge=1, le=50)
    unit_title: Optional[str] = Field(default=None, min_length=2, max_length=255)
    parent_topic_id: Optional[str] = None


class SyllabusTopicMergeRequest(BaseModel):
    target_topic_id: str = Field(min_length=8, max_length=64)


# ---------- Documents, Ingestion, Duplicate HITL ----------


class DocumentResponse(BaseModel):
    id: str
    subject_id: Optional[str] = None
    original_filename: str
    doc_format: str
    material_type: str
    material_type_confidence: float
    status: str
    is_duplicate: bool
    duplicate_of_doc_id: Optional[str] = None
    chunk_count: int = 0
    ocr_used: bool = False
    ocr_avg_confidence: Optional[float] = None
    source_url: Optional[str] = None
    external_id: Optional[str] = None
    media_duration_sec: Optional[float] = None
    transcript_language: Optional[str] = None
    transcript_source: Optional[str] = None
    created_at: datetime


class ExtractedPageBlock(BaseModel):
    chunk_index: int
    page_number: Optional[int] = None
    slide_number: Optional[int] = None
    section_title: Optional[str] = None
    ref_label: str
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    source_modality: str = "text"
    ocr_confidence: Optional[float] = None
    text: str


class DocumentExtractedTextResponse(BaseModel):
    document_id: str
    original_filename: str
    doc_format: str
    ocr_used: bool = False
    ocr_avg_confidence: Optional[float] = None
    page_count: int = 1
    has_image_preview: bool = False
    source_url: Optional[str] = None
    media_duration_sec: Optional[float] = None
    transcript_language: Optional[str] = None
    transcript_source: Optional[str] = None
    media_meta: dict[str, Any] = Field(default_factory=dict)
    blocks: list[ExtractedPageBlock] = Field(default_factory=list)


class EditedTextBlockIn(BaseModel):
    page_number: Optional[int] = None
    ref_label: Optional[str] = None
    section_title: Optional[str] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    source_modality: str = "text"
    ocr_confidence: Optional[float] = None
    text: str = Field(min_length=1, max_length=100_000)


class DocumentExtractedTextPatchRequest(BaseModel):
    blocks: list[EditedTextBlockIn] = Field(min_length=1, max_length=500)


# ---------- Phase 10B: YouTube & Audio/Video Lecture Import ----------


class YouTubePreviewRequest(BaseModel):
    url: str = Field(min_length=8, max_length=600)


class YouTubeTrackOut(BaseModel):
    language_code: str
    language_name: str
    is_generated: bool


class YouTubePreviewResponse(BaseModel):
    video_id: str
    canonical_url: str
    title: str
    author_name: Optional[str] = None
    thumbnail_url: Optional[str] = None
    captions_available: bool
    available_languages: list[YouTubeTrackOut] = Field(default_factory=list)
    fallback_required: bool
    fallback_reason: Optional[str] = None


class YouTubeImportRequest(BaseModel):
    url: str = Field(min_length=8, max_length=600)
    subject_id: Optional[str] = None
    syllabus_id: Optional[str] = None
    language_code: Optional[str] = None
    daily_hours: float = Field(default=2.0, ge=0.5, le=16.0)
    background: bool = True


class TranscriptFallbackImportRequest(BaseModel):
    title: str = Field(min_length=2, max_length=255)
    raw_text: str = Field(min_length=15, max_length=500_000)
    subject_id: Optional[str] = None
    syllabus_id: Optional[str] = None
    source_url: Optional[str] = None
    language_code: Optional[str] = "en"
    daily_hours: float = Field(default=2.0, ge=0.5, le=16.0)
    background: bool = False


class DocumentUploadAcceptedResponse(BaseModel):
    mode: Literal["background", "sync"]
    job_id: Optional[str] = None
    thread_id: str
    status: str
    interrupted: bool = False
    next_nodes: list[str] = Field(default_factory=list)
    document_id: Optional[str] = None
    duplicate_result: dict[str, Any] = Field(default_factory=dict)
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)


class DuplicateDecisionRequest(BaseModel):
    decision: Literal["keep", "merge", "discard"]
    thread_id: Optional[str] = None


# ---------- RAG Chat ----------


class RAGAskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    subject_id: Optional[str] = None
    document_ids: Optional[list[str]] = None
    session_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=12)


class RAGAskWithSessionResponse(RAGAnswerResponse):
    session_id: str
    user_message_id: str
    assistant_message_id: str


class ChatSessionSummary(BaseModel):
    id: str
    subject_id: Optional[str] = None
    title: str
    created_at: datetime


class ChatMessageOut(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    abstained: bool
    ai_generated: bool
    created_at: datetime


# ---------- Study Planner ----------


class StudyTaskOut(BaseModel):
    id: str
    topic_id: str
    topic_title: str
    unit_number: int
    unit_title: str = ""
    subject_id: Optional[str] = None
    subject_name: Optional[str] = None
    subject_code: Optional[str] = None
    scheduled_date: date
    duration_mins: int
    priority_score: float
    task_type: str
    status: str
    material_coverage_status: str = "missing"
    mastery_status: str = "not_assessed"
    supporting_materials: list[dict[str, Any]] = Field(default_factory=list)
    grouped_subtopics: list[str] = Field(default_factory=list)
    priority_explanation: dict[str, Any] = Field(default_factory=dict)


class StudyPlanResponse(BaseModel):
    plan_id: Optional[str] = None
    daily_hours: float = 2.0
    scheduler_source: str = "xgboost_priority"
    cold_start_notice: Optional[str] = None
    time_budget_warning: Optional[str] = None
    total_required_hours: float = 0.0
    total_available_hours: float = 0.0
    missing_material_topics_count: int = 0
    tasks: list[StudyTaskOut] = Field(default_factory=list)


class ReplanRequest(BaseModel):
    daily_hours: float = Field(default=2.0, ge=0.5, le=16.0)
    subject_id: Optional[str] = None
    unit_numbers: Optional[list[int]] = None
    exam_date: Optional[date] = None
    horizon_days: int = Field(default=14, ge=3, le=60)


# ---------- Quizzes & Assessment Feedback ----------


class QuizGenerateRequest(BaseModel):
    topic_id: Optional[str] = None
    subject_id: Optional[str] = None
    unit_number: Optional[int] = Field(default=None, ge=1, le=50)
    document_ids: Optional[list[str]] = None
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    quiz_type: Literal[
        "mcq",
        "short_answer",
        "descriptive",
        "conceptual",
        "comparison",
        "application",
        "flashcard",
    ] = "mcq"
    num_questions: int = Field(default=3, ge=1, le=10)
    background: bool = False


class QuizQuestionPublic(BaseModel):
    question_id: str
    question_text: str
    options: list[str] = Field(default_factory=list)
    source_citation: str
    grounding_verified: bool
    correct_answer: Optional[str] = None
    explanation: Optional[str] = None


class QuizQuestionFeedback(BaseModel):
    question_id: str
    question_text: str
    user_answer: str
    correct_answer: str
    is_correct: bool
    points_earned: float = 0.0
    feedback_note: str = ""
    explanation: str
    source_citation: str


class QuizDetailResponse(BaseModel):
    quiz_id: Optional[str] = None
    status: str = "completed"
    topic_id: Optional[str] = None
    difficulty: str
    quiz_type: str
    question_count: int = 0
    warning_message: Optional[str] = None
    created_at: Optional[datetime] = None
    questions: list[QuizQuestionPublic] = Field(default_factory=list)
    job_id: Optional[str] = None


class QuizSubmitRequest(BaseModel):
    answers: dict[str, str] = Field(default_factory=dict)
    daily_hours: float = Field(default=2.0, ge=0.5, le=16.0)


class QuizSubmitResponse(BaseModel):
    attempt_id: str
    quiz_id: str
    score_pct: float
    mastery_status: str
    mastery_score: Optional[float] = None
    recommended_difficulty: str
    requires_replan: bool
    is_cold_start: bool
    plan_updated: bool = False
    next_quiz: Optional[dict[str, Any]] = None
    question_results: list[QuizQuestionFeedback] = Field(default_factory=list)
    inter_agent_messages: list[dict[str, Any]] = Field(default_factory=list)
    agent_trace: list[dict[str, Any]] = Field(default_factory=list)


class PendingDuplicateOut(BaseModel):
    duplicate_doc_id: str
    duplicate_filename: str
    primary_doc_id: str
    primary_filename: str
    dup_type: str
    similarity_score: float
    thread_id: Optional[str] = None
    created_at: datetime


class ModelPerformanceResponse(BaseModel):
    selected_models: dict[str, Any] = Field(default_factory=dict)
    all_eval_reports: list[str] = Field(default_factory=list)
    loss_curves: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)


# ---------- Progress, Agent Runs & Background Jobs ----------


class ProgressOverviewResponse(BaseModel):
    user_id: str
    overall_material_coverage_pct: float
    overall_study_completion_pct: float
    overall_mastery_pct: Optional[float] = None
    assessed_topics_count: int
    total_topics_count: int
    flashcards_needs_revision_count: int = 0
    flashcards_known_count: int = 0
    weak_topics: list[dict[str, Any]] = Field(default_factory=list)
    revision_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    recent_attempts: list[dict[str, Any]] = Field(default_factory=list)
    topics: list[SyllabusTopicDetail] = Field(default_factory=list)


class AgentRunOut(BaseModel):
    id: str
    thread_id: str
    workflow_type: str
    agent_name: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int
    created_at: datetime


class BackgroundJobResponse(BaseModel):
    id: str
    job_type: str
    status: str
    progress_pct: float
    current_step: str
    thread_id: str
    result: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class DocumentPatchRequest(BaseModel):
    original_filename: Optional[str] = Field(default=None, min_length=1, max_length=255)
    subject_id: Optional[str] = None
    update_subject: bool = False


class DocumentDeleteResponse(BaseModel):
    deleted_document_id: str
    cancelled_jobs: int = 0
    deleted_chunks: int = 0
    removed_disk_file: bool = False
    syllabi_marked_dirty: int = 0


# ---------- Smart Revision (Batch 6) ----------


class RevisionGenerateRequest(BaseModel):
    subject_id: Optional[str] = None
    topic_id: Optional[str] = None
    unit_number: Optional[int] = None
    document_ids: Optional[list[str]] = None
    scope: Literal["topic", "unit", "subject"] = "topic"
    mode: Literal["keywords", "summary", "visual", "flashcards", "cheatsheet"] = "summary"
    force_refresh: bool = False


class FlashcardReviewRequest(BaseModel):
    artifact_id: Optional[str] = None
    topic_id: Optional[str] = None
    card_key: str
    front: str
    back: str
    confidence_label: Literal["known", "needs_revision"]


class FlashcardReviewResponse(BaseModel):
    id: str
    card_key: str
    topic_id: Optional[str] = None
    confidence_label: str
    ease_factor: float
    interval_days: int
    repetitions: int
    next_review_at: datetime
    planner_task_created: bool = False
    note: str


class RevisionArtifactResponse(BaseModel):
    id: str
    subject_id: Optional[str] = None
    topic_id: Optional[str] = None
    mode: str
    concept_title: str
    insufficient_evidence: bool = False
    message: Optional[str] = None
    content: dict[str, Any] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    updated_at: datetime
