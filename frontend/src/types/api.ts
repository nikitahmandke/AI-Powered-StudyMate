export interface HealthResponse {
  status: "ok" | "degraded";
  app_name: string;
  database_backend: string;
  sqlite_journal_mode: string;
  chroma_collection: string;
  tesseract_configured: boolean;
  tesseract_available: boolean;
  ml_data_root: string;
  ml_cache_root: string;
}

export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  consent_accepted_at?: string | null;
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: "bearer";
  expires_in_seconds: number;
  user: UserProfile;
}

export interface SubjectItem {
  id: string;
  name: string;
  code: string;
  exam_date?: string | null;
  daily_hours_pref?: number | null;
  notes?: string | null;
  is_archived?: boolean;
  created_at: string;
  latest_syllabus_id?: string | null;
  material_coverage_pct: number;
  topic_count: number;
}

export interface SubjectImpactResponse {
  subject_id: string;
  subject_name: string;
  documents_count: number;
  syllabi_count: number;
  topics_count: number;
  study_tasks_count: number;
  quizzes_count: number;
  revision_artifacts_count: number;
  chat_sessions_count: number;
  mastery_records_count: number;
}

export interface SyllabusPreviewResponse {
  subject_id: string;
  source_filename: string;
  has_existing_syllabus: boolean;
  total_main_topics: number;
  total_subtopics: number;
  preserved_topics_count: number;
  new_topics_count: number;
  removed_topics_count: number;
  units: {
    unit_number: number;
    unit_title: string;
    topics: {
      topic_title: string;
      preserved: boolean;
      subtopics: { topic_title: string; preserved: boolean }[];
    }[];
  }[];
}

export interface DocumentDeleteResponse {
  deleted_document_id: string;
  cancelled_jobs: number;
  deleted_chunks: number;
  removed_disk_file: boolean;
  syllabi_marked_dirty: number;
}

export interface SupportingEvidenceRef {
  doc_id: string;
  filename: string;
  ref_label: string;
  score: number;
  doc_format?: string | null;
  page_number?: number | null;
  source_url?: string | null;
  start_sec?: number | null;
}

export interface SyllabusTopicDetail {
  topic_id: string;
  parent_topic_id?: string | null;
  node_level?: "topic" | "subtopic";
  order_index?: number;
  unit_number: number;
  unit_title: string;
  topic_title: string;
  material_coverage_status: "covered" | "partial" | "missing";
  material_coverage_score: number;
  study_completion_pct: number;
  mastery_status: "not_assessed" | "weak" | "developing" | "mastered";
  mastery_score?: number | null;
  attempts_count?: number;
  is_cold_start?: boolean;
  evidence?: SupportingEvidenceRef[];
}

export interface SyllabusUnitGroup {
  unit_number: number;
  unit_title: string;
  topic_count: number;
  subtopic_count: number;
  coverage_pct: number;
  completion_pct: number;
  mastery_summary: string;
  topics: SyllabusTopicDetail[];
}

export interface SyllabusCoverageResponse {
  syllabus_id: string;
  subject_id: string;
  source_filename?: string;
  material_coverage_pct: number;
  covered_count: number;
  partial_count: number;
  missing_count: number;
  cached?: boolean;
  units?: SyllabusUnitGroup[];
  topics: SyllabusTopicDetail[];
}

export interface DocumentItem {
  id: string;
  subject_id?: string | null;
  original_filename: string;
  doc_format: string;
  material_type: string;
  material_type_confidence: number;
  status: string;
  is_duplicate: boolean;
  duplicate_of_doc_id?: string | null;
  chunk_count: number;
  ocr_used?: boolean;
  ocr_avg_confidence?: number | null;
  source_url?: string | null;
  external_id?: string | null;
  media_duration_sec?: number | null;
  transcript_language?: string | null;
  transcript_source?: string | null;
  created_at: string;
}

export interface ExtractedPageBlock {
  chunk_index: number;
  page_number?: number | null;
  slide_number?: number | null;
  section_title?: string | null;
  ref_label: string;
  start_sec?: number | null;
  end_sec?: number | null;
  source_modality: string;
  ocr_confidence?: number | null;
  text: string;
}

export interface EditedTextBlockInput {
  page_number?: number | null;
  ref_label?: string | null;
  section_title?: string | null;
  start_sec?: number | null;
  end_sec?: number | null;
  source_modality?: string;
  ocr_confidence?: number | null;
  text: string;
}

export interface DocumentExtractedTextResponse {
  document_id: string;
  original_filename: string;
  doc_format: string;
  ocr_used: boolean;
  ocr_avg_confidence?: number | null;
  page_count: number;
  has_image_preview: boolean;
  source_url?: string | null;
  media_duration_sec?: number | null;
  transcript_language?: string | null;
  transcript_source?: string | null;
  media_meta: Record<string, any>;
  blocks: ExtractedPageBlock[];
}

export interface YouTubeTrackOut {
  language_code: string;
  language_name: string;
  is_generated: boolean;
}

export interface YouTubePreviewResponse {
  video_id: string;
  canonical_url: string;
  title: string;
  author_name?: string | null;
  thumbnail_url?: string | null;
  captions_available: boolean;
  available_languages: YouTubeTrackOut[];
  fallback_required: boolean;
  fallback_reason?: string | null;
}

export interface DocumentUploadResponse {
  mode: "background" | "sync";
  job_id?: string | null;
  thread_id: string;
  status: string;
  interrupted: boolean;
  next_nodes: string[];
  document_id?: string | null;
  duplicate_result: Record<string, unknown>;
  agent_trace: Array<Record<string, unknown>>;
}

export interface PendingDuplicate {
  duplicate_doc_id: string;
  duplicate_filename: string;
  primary_doc_id: string;
  primary_filename: string;
  dup_type: string;
  similarity_score: number;
  thread_id?: string | null;
  created_at: string;
}

export interface CitationRef {
  doc_id: string;
  source_filename: string;
  doc_format: "pdf" | "pptx" | "docx" | "txt" | "image" | "handwritten" | "youtube" | "audio" | "video" | "transcript";
  reference_label: string;
  snippet: string;
  verified: boolean;
  page_number?: number | null;
  source_url?: string | null;
  start_sec?: number | null;
  end_sec?: number | null;
  timestamp_link?: string | null;
  source_modality?: string | null;
}

export interface RAGAskResponse {
  answer: string;
  abstained: boolean;
  ai_generated: boolean;
  citations: CitationRef[];
  retrieval_max_score: number;
  timestamp: string;
  session_id: string;
  user_message_id: string;
  assistant_message_id: string;
}

export interface ChatSessionSummary {
  id: string;
  subject_id?: string | null;
  title: string;
  created_at: string;
}

export interface ChatMessageItem {
  id: string;
  session_id: string;
  role: string;
  content: string;
  citations: CitationRef[];
  abstained: boolean;
  ai_generated: boolean;
  created_at: string;
}

export interface StudyTaskItem {
  id: string;
  topic_id: string;
  topic_title: string;
  unit_number: number;
  unit_title?: string;
  subject_id?: string | null;
  subject_name?: string | null;
  subject_code?: string | null;
  scheduled_date: string;
  duration_mins: number;
  priority_score: number;
  task_type: string;
  status: string;
  material_coverage_status?: "covered" | "partial" | "missing";
  mastery_status?: "not_assessed" | "weak" | "developing" | "mastered";
  supporting_materials?: Array<{ doc_id?: string; filename: string; ref_label: string; score?: number }>;
  grouped_subtopics?: string[];
  priority_explanation: {
    reasons?: string[];
    features?: Record<string, number>;
  };
}

export interface StudyPlanResponse {
  plan_id?: string | null;
  daily_hours: number;
  scheduler_source: string;
  cold_start_notice?: string | null;
  time_budget_warning?: string | null;
  total_required_hours?: number;
  total_available_hours?: number;
  missing_material_topics_count?: number;
  tasks: StudyTaskItem[];
}

export interface QuizQuestionPublic {
  question_id: string;
  question_text: string;
  options: string[];
  source_citation: string;
  grounding_verified: boolean;
  correct_answer?: string | null;
  explanation?: string | null;
}

export interface QuizDetail {
  quiz_id?: string | null;
  status: string;
  topic_id?: string | null;
  difficulty: string;
  quiz_type: string;
  question_count: number;
  warning_message?: string | null;
  created_at?: string | null;
  questions: QuizQuestionPublic[];
  job_id?: string | null;
}

export interface QuizQuestionFeedback {
  question_id: string;
  question_text: string;
  user_answer: string;
  correct_answer: string;
  is_correct: boolean;
  points_earned?: number;
  feedback_note?: string;
  explanation: string;
  source_citation: string;
}

export interface QuizSubmitResponse {
  attempt_id: string;
  quiz_id: string;
  score_pct: number;
  mastery_status: string;
  mastery_score?: number | null;
  recommended_difficulty: string;
  requires_replan: boolean;
  is_cold_start: boolean;
  plan_updated: boolean;
  next_quiz?: Record<string, unknown> | null;
  question_results: QuizQuestionFeedback[];
  inter_agent_messages: Array<Record<string, unknown>>;
  agent_trace: Array<Record<string, unknown>>;
}

export interface ProgressOverview {
  user_id: string;
  overall_material_coverage_pct: number;
  overall_study_completion_pct: number;
  overall_mastery_pct?: number | null;
  assessed_topics_count: number;
  total_topics_count: number;
  flashcards_needs_revision_count?: number;
  flashcards_known_count?: number;
  weak_topics?: Array<{
    topic_id: string;
    unit_number: number;
    topic_title: string;
    mastery_score: number;
    mastery_status: string;
    attempts_count: number;
  }>;
  revision_recommendations?: Array<{
    source: string;
    topic_id: string;
    topic_title: string;
    unit_number: number;
    priority: string;
    reason: string;
  }>;
  recent_attempts: Array<{
    attempt_id: string;
    quiz_id: string;
    topic_id?: string | null;
    topic_title?: string;
    quiz_type?: string;
    difficulty?: string;
    score_pct: number;
    submitted_at: string;
  }>;
  topics: SyllabusTopicDetail[];
}

export interface AgentRunItem {
  id: string;
  thread_id: string;
  workflow_type: string;
  agent_name: string;
  status: string;
  details: Record<string, unknown>;
  latency_ms: number;
  created_at: string;
}

export interface BackgroundJobItem {
  id: string;
  job_type: string;
  status: string;
  progress_pct: number;
  current_step: string;
  thread_id: string;
  result?: Record<string, unknown> | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

export interface JobSSEEventPayload {
  job_id: string;
  job_type: string;
  status: "queued" | "running" | "waiting_hitl" | "completed" | "failed" | "cancelled";
  progress_pct: number;
  current_step: string;
  thread_id: string;
  result?: Record<string, unknown> | null;
  error_message?: string | null;
}

export interface ModelPerformanceResponse {
  selected_models: Record<string, Record<string, unknown>>;
  all_eval_reports: string[];
  loss_curves: Record<string, Array<Record<string, number | string | null>>>;
}

export type RevisionMode = "keywords" | "summary" | "visual" | "flashcards" | "cheatsheet";

export interface RevisionArtifact {
  id: string;
  subject_id?: string | null;
  topic_id?: string | null;
  mode: RevisionMode | string;
  concept_title: string;
  insufficient_evidence: boolean;
  message?: string | null;
  content: Record<string, any>;
  citations: string[];
  updated_at: string;
}

export interface FlashcardReviewResult {
  id: string;
  card_key: string;
  topic_id?: string | null;
  confidence_label: string;
  ease_factor: number;
  interval_days: number;
  repetitions: number;
  next_review_at: string;
  planner_task_created: boolean;
  note: string;
}

export interface RevisionReviewsSummary {
  total_reviewed: number;
  needs_revision_count: number;
  known_count: number;
  upcoming: Array<{
    card_key: string;
    topic_id?: string | null;
    front: string;
    confidence_label: string;
    interval_days: number;
    next_review_at?: string | null;
  }>;
}
