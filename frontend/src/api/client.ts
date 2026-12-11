import type {
  AgentRunItem,
  AuthTokenResponse,
  BackgroundJobItem,
  ChatMessageItem,
  ChatSessionSummary,
  DocumentDeleteResponse,
  DocumentExtractedTextResponse,
  DocumentItem,
  DocumentUploadResponse,
  EditedTextBlockInput,
  FlashcardReviewResult,
  HealthResponse,
  JobSSEEventPayload,
  ModelPerformanceResponse,
  PendingDuplicate,
  ProgressOverview,
  QuizDetail,
  QuizSubmitResponse,
  RAGAskResponse,
  RevisionArtifact,
  RevisionMode,
  RevisionReviewsSummary,
  StudyPlanResponse,
  SubjectImpactResponse,
  SubjectItem,
  SyllabusCoverageResponse,
  SyllabusPreviewResponse,
  UserProfile,
  YouTubePreviewResponse,
} from "../types/api";

const TOKEN_STORAGE_KEY = "studymate_jwt_token";
const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(init.headers);
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!resp.ok) {
    let msg = `Request failed (${resp.status})`;
    try {
      const data = await resp.json();
      if (typeof data?.detail === "string") {
        msg = data.detail;
      } else if (Array.isArray(data?.detail) && data.detail.length > 0) {
        msg = data.detail.map((d: { msg?: string }) => d.msg || "Validation error").join("; ");
      }
    } catch {
      // keep fallback message
    }
    throw new ApiError(resp.status, msg);
  }

  if (resp.status === 204) {
    return undefined as T;
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  // Auth
  register: (payload: { email: string; password: string; full_name: string; consent_accepted?: boolean }) =>
    request<AuthTokenResponse>("/api/v1/auth/register", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  login: (payload: { email: string; password: string }) =>
    request<AuthTokenResponse>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  logout: () => request<{ status: string }>("/api/v1/auth/logout", { method: "POST" }),
  me: () => request<UserProfile>("/api/v1/auth/me"),
  updateProfile: (payload: { full_name: string; email: string }) =>
    request<UserProfile>("/api/v1/auth/me", {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  changePassword: (payload: { current_password: string; new_password: string; confirm_password: string }) =>
    request<{ status: string; sessions_revoked: boolean; detail: string }>("/api/v1/auth/change-password", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Subjects & Syllabi
  listSubjects: (includeArchived = false) =>
    request<SubjectItem[]>(`/api/v1/subjects${includeArchived ? "?include_archived=true" : ""}`),
  createSubject: (payload: {
    name: string;
    code: string;
    exam_date?: string | null;
    daily_hours_pref?: number | null;
    notes?: string | null;
  }) =>
    request<SubjectItem>("/api/v1/subjects", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  updateSubject: (
    subjectId: string,
    payload: {
      name?: string;
      code?: string;
      exam_date?: string | null;
      clear_exam_date?: boolean;
      daily_hours_pref?: number | null;
      notes?: string | null;
      is_archived?: boolean;
    }
  ) =>
    request<SubjectItem>(`/api/v1/subjects/${subjectId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  getSubjectImpact: (subjectId: string) =>
    request<SubjectImpactResponse>(`/api/v1/subjects/${subjectId}/impact`),
  deleteSubject: (subjectId: string, deleteMaterials = false) =>
    request<{ deleted_subject_id: string; delete_materials: boolean; affected_documents: number }>(
      `/api/v1/subjects/${subjectId}?delete_materials=${deleteMaterials ? "true" : "false"}`,
      { method: "DELETE" }
    ),
  previewSyllabusText: (subjectId: string, payload: { source_filename: string; raw_text: string }) =>
    request<SyllabusPreviewResponse>(`/api/v1/subjects/${subjectId}/syllabus/preview`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  previewSyllabusFile: (subjectId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<SyllabusPreviewResponse>(`/api/v1/subjects/${subjectId}/syllabus/file/preview`, {
      method: "POST",
      body: fd,
    });
  },
  uploadSyllabusText: (subjectId: string, payload: { source_filename: string; raw_text: string }) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/syllabus`, {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadSyllabusFile: (subjectId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/syllabus/file`, {
      method: "POST",
      body: fd,
    });
  },
  getSubjectCoverage: (subjectId: string, refresh = false) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/coverage${refresh ? "?refresh=true" : ""}`),
  refreshSubjectCoverage: (subjectId: string) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/coverage/refresh`, { method: "POST" }),
  reparseSubjectSyllabus: (subjectId: string) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/syllabus/reparse`, { method: "POST" }),
  updateSyllabusTopic: (
    subjectId: string,
    topicId: string,
    payload: { topic_title?: string; unit_number?: number; unit_title?: string; parent_topic_id?: string | null }
  ) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/syllabus/topics/${topicId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  mergeSyllabusTopics: (subjectId: string, sourceTopicId: string, targetTopicId: string) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/syllabus/topics/${sourceTopicId}/merge`, {
      method: "POST",
      body: JSON.stringify({ target_topic_id: targetTopicId }),
    }),
  deleteSyllabusTopic: (subjectId: string, topicId: string) =>
    request<SyllabusCoverageResponse>(`/api/v1/subjects/${subjectId}/syllabus/topics/${topicId}`, {
      method: "DELETE",
    }),

  // Documents & Duplicate HITL
  uploadDocument: (params: {
    file: File;
    subjectId?: string;
    syllabusId?: string;
    preferHandwritten?: boolean;
    ocrMode?: "fast" | "accurate";
    pageStart?: number | null;
    pageEnd?: number | null;
    autoGenerateQuiz?: boolean;
    dailyHours?: number;
    background?: boolean;
  }) => {
    const fd = new FormData();
    fd.append("file", params.file);
    if (params.subjectId) fd.append("subject_id", params.subjectId);
    if (params.syllabusId) fd.append("syllabus_id", params.syllabusId);
    fd.append("prefer_handwritten", String(Boolean(params.preferHandwritten)));
    if (params.ocrMode) fd.append("ocr_mode", params.ocrMode);
    if (params.pageStart != null && params.pageStart > 0) fd.append("page_start", String(params.pageStart));
    if (params.pageEnd != null && params.pageEnd > 0) fd.append("page_end", String(params.pageEnd));
    fd.append("auto_generate_quiz", String(Boolean(params.autoGenerateQuiz)));
    fd.append("daily_hours", String(params.dailyHours ?? 2.0));
    fd.append("background", String(params.background ?? true));
    return request<DocumentUploadResponse>("/api/v1/documents/upload", {
      method: "POST",
      body: fd,
    });
  },
  listDocuments: () => request<DocumentItem[]>("/api/v1/documents"),
  patchDocument: (
    docId: string,
    payload: { original_filename?: string; subject_id?: string | null; update_subject?: boolean }
  ) =>
    request<DocumentItem>(`/api/v1/documents/${docId}`, {
      method: "PATCH",
      body: JSON.stringify(payload),
    }),
  reprocessDocument: (docId: string) =>
    request<{ reindexed_count: number; skipped_count: number }>(`/api/v1/documents/${docId}/reprocess`, {
      method: "POST",
    }),
  deleteDocument: (docId: string) =>
    request<DocumentDeleteResponse>(`/api/v1/documents/${docId}`, { method: "DELETE" }),
  uploadHandwrittenBatch: (params: {
    files: File[];
    title?: string;
    subjectId?: string;
    syllabusId?: string;
    ocrMode?: "fast" | "accurate";
    pageStart?: number | null;
    pageEnd?: number | null;
    dailyHours?: number;
    background?: boolean;
  }) => {
    const fd = new FormData();
    params.files.forEach((f) => fd.append("files", f));
    if (params.title) fd.append("title", params.title);
    if (params.subjectId) fd.append("subject_id", params.subjectId);
    if (params.syllabusId) fd.append("syllabus_id", params.syllabusId);
    if (params.ocrMode) fd.append("ocr_mode", params.ocrMode);
    if (params.pageStart != null && params.pageStart > 0) fd.append("page_start", String(params.pageStart));
    if (params.pageEnd != null && params.pageEnd > 0) fd.append("page_end", String(params.pageEnd));
    fd.append("daily_hours", String(params.dailyHours ?? 2.0));
    fd.append("background", String(params.background ?? true));
    return request<DocumentUploadResponse>("/api/v1/documents/upload-handwritten-batch", {
      method: "POST",
      body: fd,
    });
  },
  getExtractedText: (docId: string) =>
    request<DocumentExtractedTextResponse>(`/api/v1/documents/${docId}/extracted-text`),
  updateExtractedText: (docId: string, blocks: EditedTextBlockInput[]) =>
    request<{ document_id: string; indexed_chunks: number; material_type: string; user_edited: boolean }>(
      `/api/v1/documents/${docId}/extracted-text`,
      {
        method: "PATCH",
        body: JSON.stringify({ blocks }),
      }
    ),
  fetchProtectedBlobUrl: async (path: string): Promise<string> => {
    const token = getStoredToken();
    const resp = await fetch(`${API_BASE}${path}`, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!resp.ok) throw new ApiError(resp.status, `Failed to load resource (${resp.status}).`);
    const blob = await resp.blob();
    return URL.createObjectURL(blob);
  },
  previewYouTube: (url: string) =>
    request<YouTubePreviewResponse>("/api/v1/materials/youtube/preview", {
      method: "POST",
      body: JSON.stringify({ url }),
    }),
  importYouTube: (payload: {
    url: string;
    subject_id?: string;
    syllabus_id?: string;
    language_code?: string;
    daily_hours?: number;
    background?: boolean;
  }) =>
    request<DocumentUploadResponse>("/api/v1/materials/youtube/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importTranscriptText: (payload: {
    title: string;
    raw_text: string;
    subject_id?: string;
    syllabus_id?: string;
    source_url?: string;
    language_code?: string;
    daily_hours?: number;
    background?: boolean;
  }) =>
    request<DocumentUploadResponse>("/api/v1/materials/transcript/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  uploadCaptionFile: (params: {
    file: File;
    title?: string;
    subjectId?: string;
    syllabusId?: string;
    sourceUrl?: string;
    languageCode?: string;
  }) => {
    const fd = new FormData();
    fd.append("file", params.file);
    if (params.title) fd.append("title", params.title);
    if (params.subjectId) fd.append("subject_id", params.subjectId);
    if (params.syllabusId) fd.append("syllabus_id", params.syllabusId);
    if (params.sourceUrl) fd.append("source_url", params.sourceUrl);
    if (params.languageCode) fd.append("language_code", params.languageCode);
    return request<DocumentUploadResponse>("/api/v1/materials/transcript/upload-caption-file", {
      method: "POST",
      body: fd,
    });
  },
  uploadMediaLecture: (params: {
    file: File;
    subjectId?: string;
    syllabusId?: string;
    modelSize?: "base" | "small";
    language?: string;
    extractVideoSlides?: boolean;
    dailyHours?: number;
  }) => {
    const fd = new FormData();
    fd.append("file", params.file);
    if (params.subjectId) fd.append("subject_id", params.subjectId);
    if (params.syllabusId) fd.append("syllabus_id", params.syllabusId);
    fd.append("model_size", params.modelSize ?? "base");
    fd.append("language", params.language ?? "auto");
    fd.append("extract_video_slides", String(Boolean(params.extractVideoSlides)));
    fd.append("daily_hours", String(params.dailyHours ?? 2.0));
    return request<DocumentUploadResponse>("/api/v1/materials/media/upload", {
      method: "POST",
      body: fd,
    });
  },
  listPendingDuplicates: () => request<PendingDuplicate[]>("/api/v1/documents/duplicates/pending"),
  resolveDuplicate: (docId: string, decision: "keep" | "merge" | "discard", threadId?: string | null) =>
    request<DocumentUploadResponse>(`/api/v1/documents/${docId}/duplicate-decision`, {
      method: "POST",
      body: JSON.stringify({ decision, thread_id: threadId ?? undefined }),
    }),

  // RAG Q&A
  askRag: (payload: {
    question: string;
    subject_id?: string | null;
    document_ids?: string[] | null;
    session_id?: string | null;
    top_k?: number;
  }) =>
    request<RAGAskResponse>("/api/v1/rag/ask", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listChatSessions: () => request<ChatSessionSummary[]>("/api/v1/rag/sessions"),
  getSessionMessages: (sessionId: string) =>
    request<ChatMessageItem[]>(`/api/v1/rag/sessions/${sessionId}/messages`),
  getRagSuggestions: (subjectId?: string) =>
    request<string[]>(`/api/v1/rag/suggestions${subjectId ? `?subject_id=${encodeURIComponent(subjectId)}` : ""}`),

  // Study Planner
  getActivePlan: () => request<StudyPlanResponse>("/api/v1/plans/active"),
  replan: (payload: {
    daily_hours: number;
    subject_id?: string | null;
    unit_numbers?: number[] | null;
    exam_date?: string | null;
    horizon_days?: number;
  }) =>
    request<StudyPlanResponse>("/api/v1/plans/replan", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  completeTask: (taskId: string) =>
    request<{ task_id: string; status: string; study_completion_pct: number }>(
      `/api/v1/plans/tasks/${taskId}/complete`,
      { method: "PATCH" }
    ),

  // Quizzes & Flashcards
  generateQuiz: (payload: {
    topic_id?: string | null;
    subject_id?: string | null;
    unit_number?: number | null;
    document_ids?: string[] | null;
    difficulty: "easy" | "medium" | "hard";
    quiz_type: "mcq" | "short_answer" | "descriptive" | "conceptual" | "comparison" | "application" | "flashcard";
    num_questions: number;
    background?: boolean;
  }) =>
    request<QuizDetail>("/api/v1/quizzes/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listQuizzes: () => request<QuizDetail[]>("/api/v1/quizzes"),
  getQuiz: (quizId: string) => request<QuizDetail>(`/api/v1/quizzes/${quizId}`),
  submitQuiz: (quizId: string, answers: Record<string, string>, dailyHours = 2.0) =>
    request<QuizSubmitResponse>(`/api/v1/quizzes/${quizId}/submit`, {
      method: "POST",
      body: JSON.stringify({ answers, daily_hours: dailyHours }),
    }),

  // Progress, Agents, Jobs, Models
  getProgressOverview: () => request<ProgressOverview>("/api/v1/progress/overview"),
  listAgentRuns: (params?: { thread_id?: string; workflow_type?: string; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.thread_id) qs.set("thread_id", params.thread_id);
    if (params?.workflow_type) qs.set("workflow_type", params.workflow_type);
    if (params?.limit) qs.set("limit", String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<AgentRunItem[]>(`/api/v1/agents/runs${suffix}`);
  },
  listJobs: () => request<BackgroundJobItem[]>("/api/v1/jobs"),
  getJob: (jobId: string) => request<BackgroundJobItem>(`/api/v1/jobs/${jobId}`),
  cancelJob: (jobId: string) => request<BackgroundJobItem>(`/api/v1/jobs/${jobId}/cancel`, { method: "POST" }),
  retryJob: (jobId: string) => request<BackgroundJobItem>(`/api/v1/jobs/${jobId}/retry`, { method: "POST" }),
  reindexDocuments: (docIds?: string[] | null) =>
    request<{ reindexed_count: number; skipped_count: number; reindexed: any[]; skipped: any[] }>("/api/v1/documents/reindex", {
      method: "POST",
      body: JSON.stringify(docIds && docIds.length ? { doc_ids: docIds } : {}),
    }),
  getModelPerformance: () => request<ModelPerformanceResponse>("/api/v1/models/performance"),

  // Smart Revision (Batch 6 + Phase 10C Unit/Subject Scopes)
  generateRevision: (payload: {
    subject_id?: string;
    topic_id?: string;
    unit_number?: number;
    document_ids?: string[] | null;
    scope?: "topic" | "unit" | "subject";
    mode: RevisionMode;
    force_refresh?: boolean;
  }) =>
    request<RevisionArtifact>("/api/v1/revision/generate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  generateRevisionAsync: (payload: {
    subject_id?: string;
    topic_id?: string;
    unit_number?: number;
    document_ids?: string[] | null;
    scope?: "topic" | "unit" | "subject";
    mode: RevisionMode;
    force_refresh?: boolean;
  }) =>
    request<BackgroundJobItem>("/api/v1/revision/generate/async", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getRevisionArtifact: (artifactId: string) =>
    request<RevisionArtifact>(`/api/v1/revision/artifacts/${encodeURIComponent(artifactId)}`),
  listRevisionArtifacts: (subjectId?: string, topicId?: string) => {
    const qs = new URLSearchParams();
    if (subjectId) qs.set("subject_id", subjectId);
    if (topicId) qs.set("topic_id", topicId);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return request<RevisionArtifact[]>(`/api/v1/revision/artifacts${suffix}`);
  },
  reviewFlashcard: (payload: {
    artifact_id?: string;
    topic_id?: string;
    card_key: string;
    front: string;
    back: string;
    confidence_label: "known" | "needs_revision";
  }) =>
    request<FlashcardReviewResult>("/api/v1/revision/flashcards/review", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getRevisionSummary: () => request<RevisionReviewsSummary>("/api/v1/revision/reviews/summary"),
};

/**
 * Subscribe to live Server-Sent Events (SSE) using fetch + Authorization Bearer header
 * so no authentication token or ticket is ever placed in the browser URL query string.
 */
export function subscribeJobEvents(
  jobId: string,
  onEvent: (payload: JobSSEEventPayload) => void,
  onError?: (err: string) => void
): () => void {
  const token = getStoredToken();
  if (!token) {
    onError?.("Missing authentication token for live stream.");
    return () => {};
  }

  const controller = new AbortController();
  let stopped = false;

  const url = `${API_BASE}/api/v1/jobs/${encodeURIComponent(jobId)}/events`;

  (async () => {
    try {
      const resp = await fetch(url, {
        headers: {
          Authorization: `Bearer ${token}`,
          Accept: "text/event-stream",
        },
        signal: controller.signal,
      });
      if (!resp.ok || !resp.body) {
        if (!stopped) onError?.(`Live stream failed (${resp.status}).`);
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (!stopped) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const frame = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          for (const line of frame.split(/\r?\n/)) {
            if (line.startsWith("data: ")) {
              try {
                const parsed = JSON.parse(line.slice(6)) as JobSSEEventPayload;
                onEvent(parsed);
                if (
                  parsed.status === "completed" ||
                  parsed.status === "failed" ||
                  parsed.status === "waiting_hitl" ||
                  parsed.status === "cancelled"
                ) {
                  stopped = true;
                  controller.abort();
                  return;
                }
              } catch {
                // ignore partial frame
              }
            }
          }
          boundary = buffer.indexOf("\n\n");
        }
      }
    } catch {
      if (!stopped && !controller.signal.aborted) {
        onError?.("Live stream disconnected; checking persisted job status.");
      }
    }
  })();

  return () => {
    stopped = true;
    controller.abort();
  };
}
