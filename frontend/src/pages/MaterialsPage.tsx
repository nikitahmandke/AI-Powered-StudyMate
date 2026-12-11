import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Edit3,
  ExternalLink,
  Eye,
  FileUp,
  FolderInput,
  Headphones,
  Loader2,
  MoreVertical,
  PenTool,
  RefreshCw,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Trash2,
  X,
  Youtube,
} from "lucide-react";
import { api, ApiError, subscribeJobEvents } from "../api/client";
import CitationPreviewModal, { type CitationPreviewTarget } from "../components/CitationPreviewModal";
import type {
  BackgroundJobItem,
  DocumentItem,
  JobSSEEventPayload,
  PendingDuplicate,
  SubjectItem,
  YouTubePreviewResponse,
} from "../types/api";

type MaterialTab = "documents" | "handwritten" | "youtube" | "media";

export default function MaterialsPage() {
  const [activeTab, setActiveTab] = useState<MaterialTab>("documents");
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [pendingDups, setPendingDups] = useState<PendingDuplicate[]>([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);

  // Shared subject / syllabus / planning preferences
  const [subjectId, setSubjectId] = useState<string>("");
  const [dailyHours, setDailyHours] = useState(2.5);

  // Tab 1: Upload Documents
  const [file, setFile] = useState<File | null>(null);
  const [preferHandwritten, setPreferHandwritten] = useState(false);
  const [ocrMode, setOcrMode] = useState<"fast" | "accurate">("fast");
  const [pageStart, setPageStart] = useState("");
  const [pageEnd, setPageEnd] = useState("");
  const [autoQuiz, setAutoQuiz] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Tab 2: Handwritten Notes (Single or Multi-Page Image Batch / Scanned PDF)
  const [hwFiles, setHwFiles] = useState<File[]>([]);
  const [hwTitle, setHwTitle] = useState("");
  const hwInputRef = useRef<HTMLInputElement | null>(null);

  // Tab 3: YouTube Lecture + Fallbacks
  const [ytUrl, setYtUrl] = useState("");
  const [ytPreview, setYtPreview] = useState<YouTubePreviewResponse | null>(null);
  const [ytLang, setYtLang] = useState("");
  const [ytPreviewing, setYtPreviewing] = useState(false);
  const [fallbackTitle, setFallbackTitle] = useState("");
  const [fallbackText, setFallbackText] = useState("");
  const [captionFile, setCaptionFile] = useState<File | null>(null);

  // Tab 4: Audio/Video Whisper Transcription + Optional Slide OCR
  const [mediaFile, setMediaFile] = useState<File | null>(null);
  const [whisperSize, setWhisperSize] = useState<"base" | "small">("base");
  const [mediaLang, setMediaLang] = useState("auto");
  const [extractVideoSlides, setExtractVideoSlides] = useState(false);
  const mediaInputRef = useRef<HTMLInputElement | null>(null);

  // Execution / Job / Preview state
  const [jobs, setJobs] = useState<BackgroundJobItem[]>([]);
  const [uploading, setUploading] = useState(false);
  const [reindexing, setReindexing] = useState(false);
  const [liveJob, setLiveJob] = useState<JobSSEEventPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [resolvingId, setResolvingId] = useState<string | null>(null);
  const [previewTarget, setPreviewTarget] = useState<CitationPreviewTarget | null>(null);
  const [openMenuDocId, setOpenMenuDocId] = useState<string | null>(null);
  const [renamingDoc, setRenamingDoc] = useState<DocumentItem | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [reassigningDoc, setReassigningDoc] = useState<DocumentItem | null>(null);
  const [reassignSubjectId, setReassignSubjectId] = useState("");
  const [deletingDoc, setDeletingDoc] = useState<DocumentItem | null>(null);
  const [docActionBusy, setDocActionBusy] = useState(false);
  const unsubRef = useRef<(() => void) | null>(null);

  const loadData = useCallback(async () => {
    try {
      const [d, s, dups, jList] = await Promise.all([
        api.listDocuments(),
        api.listSubjects(),
        api.listPendingDuplicates(),
        api.listJobs().catch(() => [] as BackgroundJobItem[]),
      ]);
      setDocs(d);
      setSubjects(s);
      setPendingDups(dups);
      setJobs(jList);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load documents.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadData();
    return () => {
      unsubRef.current?.();
    };
  }, [loadData]);

  const attachJobStream = (jobId: string, threadId: string, successNotice: string, jobType = "ingestion", openPreviewOnDone = false) => {
    unsubRef.current?.();
    setLiveJob({
      job_id: jobId,
      job_type: jobType,
      status: "queued",
      progress_pct: 5,
      current_step: "queued_for_processing",
      thread_id: threadId,
    });

    unsubRef.current = subscribeJobEvents(
      jobId,
      (ev) => {
        setLiveJob(ev);
        if (ev.status === "completed") {
          setUploading(false);
          setNotice(successNotice);
          void loadData();
          const docId = (ev.result as any)?.document_id;
          if (openPreviewOnDone && typeof docId === "string" && docId) {
            setPreviewTarget({ doc_id: docId, source_filename: "Extracted Notes Preview", allowEdit: true });
          }
        } else if (ev.status === "waiting_hitl") {
          setUploading(false);
          setNotice("Potential duplicate detected — please choose Keep, Merge, or Discard below.");
          void loadData();
        } else if (ev.status === "failed" || ev.status === "cancelled") {
          setUploading(false);
          setError(ev.error_message || `Job ${ev.status}.`);
          void loadData();
        }
      },
      () => {
        void api.getJob(jobId).then((j) => {
          setLiveJob({
            job_id: j.id,
            job_type: j.job_type,
            status: j.status as JobSSEEventPayload["status"],
            progress_pct: j.progress_pct,
            current_step: j.current_step,
            thread_id: j.thread_id,
            result: j.result,
            error_message: j.error_message,
          });
          setUploading(false);
          void loadData();
        });
      }
    );
  };

  const selectedSyllabusId = subjects.find((s) => s.id === subjectId)?.latest_syllabus_id ?? undefined;

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) {
      setError("Please select a PDF, PPTX, DOCX, TXT, or image file.");
      return;
    }
    const parsedStart = pageStart.trim() ? Number(pageStart.trim()) : null;
    const parsedEnd = pageEnd.trim() ? Number(pageEnd.trim()) : null;
    if (parsedStart != null && parsedEnd != null && parsedStart > parsedEnd) {
      setError("PDF Page Start cannot exceed Page End.");
      return;
    }
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      const res = await api.uploadDocument({
        file,
        subjectId: subjectId || undefined,
        syllabusId: selectedSyllabusId,
        preferHandwritten,
        ocrMode,
        pageStart: parsedStart,
        pageEnd: parsedEnd,
        autoGenerateQuiz: autoQuiz,
        dailyHours,
        background: true,
      });
      setFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      if (res.job_id) {
        attachJobStream(res.job_id, res.thread_id, "Material extracted, classified, indexed, mapped, and planned.");
      }
    } catch (err) {
      setUploading(false);
      setError(err instanceof ApiError ? err.message : "Upload failed.");
    }
  };

  const handleHandwrittenUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (hwFiles.length === 0) {
      setError("Select one or more handwritten notebook photos or scanned PDF.");
      return;
    }
    const parsedStart = pageStart.trim() ? Number(pageStart.trim()) : null;
    const parsedEnd = pageEnd.trim() ? Number(pageEnd.trim()) : null;
    if (parsedStart != null && parsedEnd != null && parsedStart > parsedEnd) {
      setError("PDF Page Start cannot exceed Page End.");
      return;
    }
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      let res;
      if (hwFiles.length === 1 && hwFiles[0].name.toLowerCase().endsWith(".pdf")) {
        res = await api.uploadDocument({
          file: hwFiles[0],
          subjectId: subjectId || undefined,
          syllabusId: selectedSyllabusId,
          preferHandwritten: true,
          ocrMode,
          pageStart: parsedStart,
          pageEnd: parsedEnd,
          dailyHours,
          background: true,
        });
      } else {
        res = await api.uploadHandwrittenBatch({
          files: hwFiles,
          title: hwTitle.trim() || undefined,
          subjectId: subjectId || undefined,
          syllabusId: selectedSyllabusId,
          ocrMode,
          pageStart: parsedStart,
          pageEnd: parsedEnd,
          dailyHours,
          background: true,
        });
      }
      setHwFiles([]);
      setHwTitle("");
      if (hwInputRef.current) hwInputRef.current.value = "";
      if (res.job_id) {
        attachJobStream(
          res.job_id,
          res.thread_id,
          "Handwritten notes extracted via TrOCR & indexed. Review and edit OCR text if needed.",
          "ingestion",
          true
        );
      }
    } catch (err) {
      setUploading(false);
      setError(err instanceof ApiError ? err.message : "Handwritten upload failed.");
    }
  };

  const handlePreviewYouTube = async () => {
    if (!ytUrl.trim()) return;
    setError(null);
    setNotice(null);
    setYtPreviewing(true);
    try {
      const p = await api.previewYouTube(ytUrl.trim());
      setYtPreview(p);
      setFallbackTitle(p.title);
      if (p.available_languages.length > 0) {
        setYtLang(p.available_languages[0].language_code);
      }
    } catch (err) {
      setYtPreview(null);
      setError(err instanceof ApiError ? err.message : "Could not preview YouTube lecture.");
    } finally {
      setYtPreviewing(false);
    }
  };

  const handleImportYouTube = async () => {
    if (!ytUrl.trim()) return;
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      const res = await api.importYouTube({
        url: ytUrl.trim(),
        subject_id: subjectId || undefined,
        syllabus_id: selectedSyllabusId,
        language_code: ytLang || undefined,
        daily_hours: dailyHours,
        background: true,
      });
      if (res.job_id) {
        attachJobStream(
          res.job_id,
          res.thread_id,
          "YouTube lecture captions imported, timestamp-chunked, indexed, and mapped cleanly.",
          "ingestion",
          true
        );
      }
    } catch (err) {
      setUploading(false);
      setError(err instanceof ApiError ? err.message : "YouTube transcript import unavailable — try the fallback options below.");
    }
  };

  const handleImportFallbackTranscript = async () => {
    if (!fallbackText.trim() && !captionFile) {
      setError("Paste lecture transcript text or choose a .SRT/.VTT file.");
      return;
    }
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      let res;
      if (captionFile) {
        res = await api.uploadCaptionFile({
          file: captionFile,
          title: fallbackTitle.trim() || captionFile.name,
          subjectId: subjectId || undefined,
          syllabusId: selectedSyllabusId,
          sourceUrl: ytUrl.trim() || undefined,
          languageCode: ytLang || "en",
        });
      } else {
        res = await api.importTranscriptText({
          title: fallbackTitle.trim() || "Lecture Transcript",
          raw_text: fallbackText.trim(),
          subject_id: subjectId || undefined,
          syllabus_id: selectedSyllabusId,
          source_url: ytUrl.trim() || undefined,
          language_code: ytLang || "en",
          daily_hours: dailyHours,
          background: false,
        });
      }
      setUploading(false);
      setFallbackText("");
      setCaptionFile(null);
      if (res.status === "waiting_hitl") {
        setNotice("Potential duplicate transcript detected — please confirm below.");
      } else {
        setNotice("Lecture transcript imported, indexed, and mapped.");
      }
      void loadData();
    } catch (err) {
      setUploading(false);
      setError(err instanceof ApiError ? err.message : "Transcript fallback import failed.");
    }
  };

  const handleUploadMedia = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!mediaFile) {
      setError("Choose an authorized audio (.mp3, .wav, .m4a) or video (.mp4, .mkv, .webm) lecture file.");
      return;
    }
    setError(null);
    setNotice(null);
    setUploading(true);
    try {
      const res = await api.uploadMediaLecture({
        file: mediaFile,
        subjectId: subjectId || undefined,
        syllabusId: selectedSyllabusId,
        modelSize: whisperSize,
        language: mediaLang,
        extractVideoSlides,
        dailyHours,
      });
      setMediaFile(null);
      if (mediaInputRef.current) mediaInputRef.current.value = "";
      if (res.job_id) {
        attachJobStream(
          res.job_id,
          res.thread_id,
          "Audio/Video lecture transcribed locally via Whisper INT8 & integrated across StudyMate.",
          "media_transcription",
          true
        );
      }
    } catch (err) {
      setUploading(false);
      setError(err instanceof ApiError ? err.message : "Media upload failed.");
    }
  };

  const handleCancelJob = async () => {
    if (!liveJob) return;
    try {
      const updated = await api.cancelJob(liveJob.job_id);
      setLiveJob({ ...liveJob, status: updated.status as JobSSEEventPayload["status"], current_step: updated.current_step });
      setUploading(false);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not cancel job.");
    }
  };

  const handleRetryJob = async () => {
    if (!liveJob) return;
    setError(null);
    setUploading(true);
    try {
      const newJob = await api.retryJob(liveJob.job_id);
      attachJobStream(
        newJob.id,
        newJob.thread_id,
        "Retried media transcription completed cleanly.",
        newJob.job_type,
        true
      );
    } catch (err) {
      setUploading(false);
      setError(err instanceof ApiError ? err.message : "Could not retry job.");
    }
  };

  const handleDuplicateDecision = async (
    docId: string,
    decision: "keep" | "merge" | "discard",
    threadId?: string | null
  ) => {
    setResolvingId(docId);
    setError(null);
    try {
      await api.resolveDuplicate(docId, decision, threadId);
      setNotice(`Duplicate resolved as '${decision}'.`);
      setLiveJob(null);
      await loadData();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to submit duplicate decision.");
    } finally {
      setResolvingId(null);
    }
  };

  const filteredDocs = docs.filter(
    (d) =>
      d.original_filename.toLowerCase().includes(search.toLowerCase()) ||
      d.material_type.toLowerCase().includes(search.toLowerCase()) ||
      d.doc_format.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Material Library &amp; Hybrid OCR</h1>
          <p className="mt-1 text-sm text-slate-500">
            Ingest documents, multi-page handwritten notes, permitted YouTube lecture transcripts, or local audio/video lectures.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 self-start">
          <button
            type="button"
            disabled={reindexing || docs.length === 0}
            onClick={async () => {
              setReindexing(true);
              setError(null);
              setNotice(null);
              try {
                const res = await api.reindexDocuments();
                setNotice(
                  `Reprocessed & normalized ${res.reindexed_count} material(s)${
                    res.skipped_count ? ` (${res.skipped_count} skipped)` : ""
                  }.`
                );
                await loadData();
              } catch (err) {
                setError(err instanceof ApiError ? err.message : "Could not reprocess materials.");
              } finally {
                setReindexing(false);
              }
            }}
            className="inline-flex items-center gap-1.5 rounded-lg border border-indigo-300 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${reindexing ? "animate-spin" : ""}`} />
            {reindexing ? "Reprocessing..." : "Reprocess / Normalize All"}
          </button>
          <button
            onClick={() => void loadData()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" /> Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs font-medium text-rose-800">{error}</div>
      )}
      {notice && (
        <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3.5 text-xs font-medium text-emerald-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{notice}</span>
        </div>
      )}

      {/* Pending HITL Duplicate Confirmation Panel */}
      {pendingDups.length > 0 && (
        <div className="space-y-3 rounded-xl border border-amber-300 bg-amber-50 p-5 shadow-sm">
          <div className="flex items-center gap-2 text-amber-900">
            <AlertTriangle className="h-5 w-5 text-amber-600" />
            <h2 className="text-sm font-bold">Human-in-the-Loop Duplicate Confirmation Required</h2>
          </div>
          {pendingDups.map((dup) => (
            <div
              key={dup.duplicate_doc_id}
              className="flex flex-col justify-between gap-3 rounded-lg border border-amber-200 bg-white p-4 sm:flex-row sm:items-center"
            >
              <div className="text-xs">
                <p className="font-semibold text-slate-900">
                  Uploaded: <span className="text-indigo-700">{dup.duplicate_filename}</span> matches{" "}
                  <span className="text-slate-700">{dup.primary_filename}</span>
                </p>
                <p className="mt-1 text-slate-500">
                  Detection: <span className="font-mono font-semibold uppercase">{dup.dup_type}</span> • Similarity:{" "}
                  <span className="font-mono">{(dup.similarity_score * 100).toFixed(1)}%</span>
                </p>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  disabled={resolvingId === dup.duplicate_doc_id}
                  onClick={() => void handleDuplicateDecision(dup.duplicate_doc_id, "keep", dup.thread_id)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  Keep Both
                </button>
                <button
                  disabled={resolvingId === dup.duplicate_doc_id}
                  onClick={() => void handleDuplicateDecision(dup.duplicate_doc_id, "merge", dup.thread_id)}
                  className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  Merge Into Existing
                </button>
                <button
                  disabled={resolvingId === dup.duplicate_doc_id}
                  onClick={() => void handleDuplicateDecision(dup.duplicate_doc_id, "discard", dup.thread_id)}
                  className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                >
                  <Trash2 className="h-3.5 w-3.5" /> Discard
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* 4 Input Modes Container */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-4 flex flex-wrap gap-2 border-b border-slate-200 pb-3">
          {[
            { id: "documents" as MaterialTab, label: "Upload Documents", icon: FileUp },
            { id: "handwritten" as MaterialTab, label: "Handwritten Notes", icon: PenTool },
            { id: "youtube" as MaterialTab, label: "YouTube Lecture", icon: Youtube },
            { id: "media" as MaterialTab, label: "Audio / Video Lecture", icon: Headphones },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
                  active ? "bg-indigo-600 text-white shadow-sm" : "bg-slate-100 text-slate-700 hover:bg-slate-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Shared Target Subject selector */}
        <div className="mb-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Target Subject (optional)</label>
            <select
              value={subjectId}
              onChange={(e) => setSubjectId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
            >
              <option value="">Auto-detect dynamically via BGE + DistilBERT</option>
              {subjects.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.code} — {s.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Daily Study Hours (for Auto-Plan)</label>
            <input
              type="number"
              min={0.5}
              max={16}
              step={0.5}
              value={dailyHours}
              onChange={(e) => setDailyHours(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>
        </div>

        {/* TAB 1: UPLOAD DOCUMENTS */}
        {activeTab === "documents" && (
          <form onSubmit={handleUpload} className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col justify-center rounded-xl border-2 border-dashed border-slate-300 bg-slate-50 p-5 text-center">
              <FileUp className="mx-auto h-8 w-8 text-indigo-500" />
              <label className="mt-2 cursor-pointer text-sm font-semibold text-indigo-600 hover:underline">
                <span>{file ? file.name : "Choose study material file"}</span>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.pptx,.docx,.txt,.md,.png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp"
                  className="sr-only"
                  onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                />
              </label>
              <p className="mt-1 text-xs text-slate-500">PDF, PPTX, DOCX, TXT, PNG/JPG (max 50 MB)</p>
            </div>

            <div className="flex flex-col justify-between space-y-3">
              <div className="space-y-2.5 text-xs text-slate-700">
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={preferHandwritten}
                    onChange={(e) => setPreferHandwritten(e.target.checked)}
                    className="rounded border-slate-300 text-indigo-600"
                  />
                  Handwritten OCR (TrOCR / Optimized CPU)
                </label>
                <div className="grid grid-cols-3 gap-2">
                  <div>
                    <label className="mb-0.5 block text-[11px] font-semibold text-slate-600">OCR Speed/Mode</label>
                    <select
                      value={ocrMode}
                      onChange={(e) => setOcrMode(e.target.value as "fast" | "accurate")}
                      className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs"
                    >
                      <option value="fast">Fast Mode (CPU Optimized)</option>
                      <option value="accurate">Accurate Mode (TrOCR Rescue)</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-0.5 block text-[11px] font-semibold text-slate-600">PDF Start Page</label>
                    <input
                      type="number"
                      min={1}
                      value={pageStart}
                      onChange={(e) => setPageStart(e.target.value)}
                      placeholder="1"
                      className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="mb-0.5 block text-[11px] font-semibold text-slate-600">PDF End Page</label>
                    <input
                      type="number"
                      min={1}
                      value={pageEnd}
                      onChange={(e) => setPageEnd(e.target.value)}
                      placeholder="All"
                      className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs"
                    />
                  </div>
                </div>
                <label className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={autoQuiz}
                    onChange={(e) => setAutoQuiz(e.target.checked)}
                    className="rounded border-slate-300 text-indigo-600"
                  />
                  Auto-generate diagnostic quiz
                </label>
              </div>
              <button
                type="submit"
                disabled={uploading || !file}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
                {uploading ? "Processing in Background..." : "Ingest & Run 5-Agent Pipeline"}
              </button>
            </div>
          </form>
        )}

        {/* TAB 2: HANDWRITTEN NOTES */}
        {activeTab === "handwritten" && (
          <form onSubmit={handleHandwrittenUpload} className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col justify-center rounded-xl border-2 border-dashed border-indigo-300 bg-indigo-50/40 p-5 text-center">
              <PenTool className="mx-auto h-8 w-8 text-indigo-600" />
              <label className="mt-2 cursor-pointer text-sm font-semibold text-indigo-700 hover:underline">
                <span>
                  {hwFiles.length > 0
                    ? `${hwFiles.length} page${hwFiles.length === 1 ? "" : "s"} selected`
                    : "Choose handwritten notebook pages or scanned PDF"}
                </span>
                <input
                  ref={hwInputRef}
                  type="file"
                  multiple
                  accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.pdf"
                  className="sr-only"
                  onChange={(e) => setHwFiles(Array.from(e.target.files ?? []))}
                />
              </label>
              <p className="mt-1 text-xs text-slate-500">
                Runs shadow flattening, deskewing, reading-order line segmentation &amp; TrOCR; opens editable preview afterward.
              </p>
              {hwFiles.length > 0 && (
                <div className="mt-2 flex flex-wrap justify-center gap-1">
                  {hwFiles.slice(0, 6).map((f) => (
                    <span key={f.name} className="rounded bg-white px-2 py-0.5 text-[10px] text-slate-700 ring-1 ring-slate-200">
                      {f.name}
                    </span>
                  ))}
                </div>
              )}
            </div>
            <div className="flex flex-col justify-between space-y-3">
              <div>
                <label className="mb-1 block text-xs font-semibold text-slate-700">Notebook Set Title (optional)</label>
                <input
                  type="text"
                  value={hwTitle}
                  onChange={(e) => setHwTitle(e.target.value)}
                  placeholder="e.g., Unit 2 Reconnaissance Handwritten Notes"
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
                />
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="mb-0.5 block text-[11px] font-semibold text-slate-600">OCR Mode</label>
                  <select
                    value={ocrMode}
                    onChange={(e) => setOcrMode(e.target.value as "fast" | "accurate")}
                    className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                  >
                    <option value="fast">Fast Mode (Recommended)</option>
                    <option value="accurate">Accurate (TrOCR Rescue)</option>
                  </select>
                </div>
                <div>
                  <label className="mb-0.5 block text-[11px] font-semibold text-slate-600">PDF Start Page</label>
                  <input
                    type="number"
                    min={1}
                    value={pageStart}
                    onChange={(e) => setPageStart(e.target.value)}
                    placeholder="1"
                    className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="mb-0.5 block text-[11px] font-semibold text-slate-600">PDF End Page</label>
                  <input
                    type="number"
                    min={1}
                    value={pageEnd}
                    onChange={(e) => setPageEnd(e.target.value)}
                    placeholder="All"
                    className="w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs"
                  />
                </div>
              </div>
              <button
                type="submit"
                disabled={uploading || hwFiles.length === 0}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <PenTool className="h-4 w-4" />}
                {uploading ? "Running Handwritten OCR..." : "Extract Handwritten Notes & Review"}
              </button>
            </div>
          </form>
        )}

        {/* TAB 3: YOUTUBE LECTURE */}
        {activeTab === "youtube" && (
          <div className="space-y-4">
            <div className="flex flex-col gap-2 sm:flex-row">
              <input
                type="url"
                value={ytUrl}
                onChange={(e) => setYtUrl(e.target.value)}
                placeholder="Paste public YouTube lecture URL (https://www.youtube.com/watch?v=...)"
                className="flex-1 rounded-lg border border-slate-300 px-3.5 py-2 text-sm"
              />
              <button
                type="button"
                disabled={ytPreviewing || !ytUrl.trim()}
                onClick={() => void handlePreviewYouTube()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
              >
                {ytPreviewing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
                Preview Lecture
              </button>
            </div>

            {ytPreview && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-xs">
                <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
                  <div>
                    <p className="font-bold text-slate-900">{ytPreview.title}</p>
                    <p className="mt-0.5 text-slate-500">
                      Video ID: <span className="font-mono">{ytPreview.video_id}</span>
                      {ytPreview.author_name ? ` • ${ytPreview.author_name}` : ""}
                    </p>
                  </div>
                  {ytPreview.captions_available && (
                    <div className="flex items-center gap-2">
                      <select
                        value={ytLang}
                        onChange={(e) => setYtLang(e.target.value)}
                        className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
                      >
                        {ytPreview.available_languages.map((tr) => (
                          <option key={tr.language_code} value={tr.language_code}>
                            {tr.language_name} ({tr.is_generated ? "auto" : "manual"})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        disabled={uploading}
                        onClick={() => void handleImportYouTube()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
                      >
                        <Youtube className="h-3.5 w-3.5" /> Import Permitted Captions
                      </button>
                    </div>
                  )}
                </div>
                {ytPreview.fallback_required && ytPreview.fallback_reason && (
                  <p className="mt-2 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-amber-900">
                    {ytPreview.fallback_reason}
                  </p>
                )}
              </div>
            )}

            {/* Compliant Fallback: Upload .SRT/.VTT or Paste Authorized Transcript */}
            <div className="rounded-xl border border-slate-200 bg-slate-50/70 p-4">
              <p className="mb-2 text-xs font-bold text-slate-700">
                Fallback / Authorized Transcript Import (.SRT, .VTT, or Pasted Lecture Transcript)
              </p>
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <input
                  type="text"
                  value={fallbackTitle}
                  onChange={(e) => setFallbackTitle(e.target.value)}
                  placeholder="Lecture title"
                  className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs"
                />
                <input
                  type="file"
                  accept=".srt,.vtt,.txt"
                  onChange={(e) => setCaptionFile(e.target.files?.[0] ?? null)}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs"
                />
              </div>
              <textarea
                rows={3}
                value={fallbackText}
                onChange={(e) => setFallbackText(e.target.value)}
                placeholder="Optional: paste lecture transcript or [MM:SS] timestamped notes here..."
                className="mt-2.5 w-full rounded-lg border border-slate-300 bg-white p-2.5 text-xs"
              />
              <div className="mt-2.5 flex justify-end">
                <button
                  type="button"
                  disabled={uploading || (!fallbackText.trim() && !captionFile)}
                  onClick={() => void handleImportFallbackTranscript()}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  Import Transcript &amp; Index
                </button>
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: AUDIO / VIDEO LECTURE (WHISPER CPU INT8) */}
        {activeTab === "media" && (
          <form onSubmit={handleUploadMedia} className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="flex flex-col justify-center rounded-xl border-2 border-dashed border-teal-300 bg-teal-50/40 p-5 text-center">
              <Headphones className="mx-auto h-8 w-8 text-teal-600" />
              <label className="mt-2 cursor-pointer text-sm font-semibold text-teal-700 hover:underline">
                <span>{mediaFile ? mediaFile.name : "Choose authorized audio or video lecture"}</span>
                <input
                  ref={mediaInputRef}
                  type="file"
                  accept=".mp3,.wav,.m4a,.ogg,.flac,.aac,.mp4,.mkv,.webm,.mov,.avi"
                  className="sr-only"
                  onChange={(e) => setMediaFile(e.target.files?.[0] ?? null)}
                />
              </label>
              <p className="mt-1 text-xs text-slate-500">MP3, WAV, M4A, MP4, MKV, WEBM (local CPU INT8 Whisper, max 200 MB)</p>
            </div>

            <div className="flex flex-col justify-between space-y-3">
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700">Whisper Model (CPU INT8)</label>
                  <select
                    value={whisperSize}
                    onChange={(e) => setWhisperSize(e.target.value as "base" | "small")}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  >
                    <option value="base">faster-whisper-base (Faster)</option>
                    <option value="small">faster-whisper-small (Higher Accuracy)</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-xs font-semibold text-slate-700">Spoken Language</label>
                  <select
                    value={mediaLang}
                    onChange={(e) => setMediaLang(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
                  >
                    <option value="auto">Auto-detect (English / Hindi)</option>
                    <option value="en">English (en)</option>
                    <option value="hi">Hindi (hi)</option>
                  </select>
                </div>
              </div>
              <label className="flex items-center gap-2 text-xs text-slate-700">
                <input
                  type="checkbox"
                  checked={extractVideoSlides}
                  onChange={(e) => setExtractVideoSlides(e.target.checked)}
                  className="rounded border-slate-300 text-teal-600"
                />
                Optional: Detect &amp; OCR presentation slide changes in video (extra CPU time)
              </label>
              <button
                type="submit"
                disabled={uploading || !mediaFile}
                className="flex w-full items-center justify-center gap-2 rounded-lg bg-teal-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
              >
                {uploading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Headphones className="h-4 w-4" />}
                {uploading ? "Transcribing Locally via Whisper..." : "Transcribe & Index Lecture"}
              </button>
            </div>
          </form>
        )}

        {/* Live SSE Progress Bar with Elapsed/ETA Telemetry, Cancel & Retry Controls */}
        {liveJob && (() => {
          const telemetry = (liveJob.result as Record<string, unknown> | null)?.telemetry as
            | {
                pages_done?: number;
                total_pages?: number;
                elapsed_sec?: number;
                eta_sec?: number;
                ocr_mode?: string;
                cached_hit?: boolean;
              }
            | undefined;
          return (
          <div className="mt-4 rounded-lg border border-indigo-200 bg-indigo-50/70 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-semibold text-indigo-900">
              <div className="flex flex-wrap items-center gap-2">
                <span>
                  Job {liveJob.job_id.slice(0, 8)} • {liveJob.current_step.replace(/_/g, " ")} ({liveJob.status})
                </span>
                {telemetry && typeof telemetry.total_pages === "number" && (
                  <span className="rounded bg-white/80 px-2 py-0.5 text-[11px] font-mono text-indigo-800 ring-1 ring-indigo-200">
                    Page {telemetry.pages_done ?? 0}/{telemetry.total_pages}
                    {typeof telemetry.elapsed_sec === "number" ? ` • ${telemetry.elapsed_sec.toFixed(1)}s elapsed` : ""}
                    {typeof telemetry.eta_sec === "number" && telemetry.eta_sec > 0 ? ` • ~${telemetry.eta_sec.toFixed(0)}s left` : ""}
                    {telemetry.ocr_mode ? ` • ${telemetry.ocr_mode}` : ""}
                  </span>
                )}
              </div>
              <div className="flex items-center gap-2">
                <span className="font-mono">{liveJob.progress_pct.toFixed(0)}%</span>
                {(liveJob.status === "queued" || liveJob.status === "running") && (
                  <button
                    type="button"
                    onClick={() => void handleCancelJob()}
                    className="inline-flex items-center gap-1 rounded bg-rose-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-rose-700"
                  >
                    <Square className="h-2.5 w-2.5" /> Cancel
                  </button>
                )}
                {(liveJob.status === "failed" || liveJob.status === "cancelled") &&
                  (liveJob.job_type === "media_transcription" || liveJob.job_type === "ingestion") && (
                    <button
                      type="button"
                      onClick={() => void handleRetryJob()}
                      className="inline-flex items-center gap-1 rounded bg-indigo-600 px-2 py-0.5 text-[10px] font-semibold text-white hover:bg-indigo-700"
                    >
                      <RotateCcw className="h-2.5 w-2.5" /> Retry
                    </button>
                  )}
              </div>
            </div>
            <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-indigo-200">
              <div
                className={`h-full transition-all duration-300 ${
                  liveJob.status === "failed" || liveJob.status === "cancelled"
                    ? "bg-rose-600"
                    : liveJob.status === "waiting_hitl"
                    ? "bg-amber-500"
                    : "bg-indigo-600"
                }`}
                style={{ width: `${Math.max(5, liveJob.progress_pct)}%` }}
              />
            </div>
          </div>
          );
        })()}
      </div>

      {/* Document Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
        <div className="flex flex-col justify-between gap-3 border-b border-slate-200 p-4 sm:flex-row sm:items-center">
          <h2 className="text-sm font-bold text-slate-900">Uploaded Documents &amp; Lectures ({filteredDocs.length})</h2>
          <div className="relative w-full sm:w-64">
            <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter filename or type..."
              className="w-full rounded-lg border border-slate-300 py-1.5 pl-9 pr-3 text-xs focus:border-indigo-500 focus:outline-none"
            />
          </div>
        </div>

        {loading ? (
          <div className="p-8 text-center text-xs text-slate-500">Loading documents...</div>
        ) : filteredDocs.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No study materials uploaded yet. Upload documents, handwritten notes, YouTube lectures, or audio/video above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-3">Source / Filename</th>
                  <th className="px-4 py-3">Subject</th>
                  <th className="px-4 py-3">Format</th>
                  <th className="px-4 py-3">Classification</th>
                  <th className="px-4 py-3">Chunks</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredDocs.map((d) => {
                  const subjMatch = subjects.find((s) => s.id === d.subject_id);
                  const matchedJob = jobs.find((j) => {
                    const rj = j.result ? JSON.stringify(j.result) : "";
                    return (
                      rj.includes(d.id) ||
                      (d.original_filename && rj.includes(d.original_filename))
                    );
                  });
                  const canCancelJob = matchedJob && (matchedJob.status === "queued" || matchedJob.status === "running");
                  const canRetryJob =
                    matchedJob &&
                    (matchedJob.status === "failed" || matchedJob.status === "cancelled") &&
                    (matchedJob.job_type === "ingestion" || matchedJob.job_type === "media_transcription");
                  const menuOpen = openMenuDocId === d.id;

                  return (
                    <tr key={d.id} className="hover:bg-slate-50">
                      <td className="px-4 py-3 font-medium text-slate-900">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span>{d.original_filename}</span>
                          {d.is_duplicate && (
                            <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                              duplicate
                            </span>
                          )}
                          {d.ocr_used && d.ocr_avg_confidence != null && (
                            <span className="rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[10px] text-indigo-700">
                              OCR {d.ocr_avg_confidence.toFixed(0)}%
                            </span>
                          )}
                          {d.transcript_language && (
                            <span className="rounded bg-teal-50 px-1.5 py-0.5 font-mono text-[10px] text-teal-700">
                              {d.transcript_language}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-4 py-3 text-slate-600">
                        {subjMatch ? (
                          <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-slate-800">
                            {subjMatch.code}
                          </span>
                        ) : (
                          <span className="text-[11px] text-slate-400">Unassigned</span>
                        )}
                      </td>
                      <td className="px-4 py-3 font-mono uppercase text-slate-600">{d.doc_format}</td>
                      <td className="px-4 py-3 text-slate-700">
                        {d.material_type.replace(/_/g, " ")}{" "}
                        <span className="font-mono text-[11px] text-slate-400">
                          ({(d.material_type_confidence * 100).toFixed(0)}%)
                        </span>
                      </td>
                      <td className="px-4 py-3 font-mono text-slate-700">{d.chunk_count}</td>
                      <td className="px-4 py-3">
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                            d.status === "indexed"
                              ? "bg-emerald-100 text-emerald-800"
                              : d.status === "discarded" || d.status === "failed"
                              ? "bg-rose-100 text-rose-800"
                              : "bg-slate-100 text-slate-700"
                          }`}
                        >
                          {d.status}
                        </span>
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="relative inline-flex items-center gap-1.5">
                          {d.source_url && (
                            <a
                              href={d.source_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="rounded border border-slate-200 p-1 text-slate-500 hover:bg-slate-100 hover:text-rose-600"
                              title="Open source lecture URL"
                            >
                              <ExternalLink className="h-3.5 w-3.5" />
                            </a>
                          )}
                          <button
                            type="button"
                            onClick={() =>
                              setPreviewTarget({
                                doc_id: d.id,
                                source_filename: d.original_filename,
                                doc_format: d.doc_format,
                                source_url: d.source_url,
                                allowEdit: true,
                              })
                            }
                            className="inline-flex items-center gap-1 rounded border border-indigo-200 bg-indigo-50 px-2 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                          >
                            <Eye className="h-3 w-3" /> Review
                          </button>

                          <button
                            type="button"
                            aria-label={`Actions for ${d.original_filename}`}
                            onClick={() => setOpenMenuDocId(menuOpen ? null : d.id)}
                            className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-100"
                          >
                            <MoreVertical className="h-3.5 w-3.5" /> Actions
                          </button>

                          {menuOpen && (
                            <div className="absolute right-0 top-full z-40 mt-1 w-52 rounded-xl border border-slate-200 bg-white py-1.5 text-left text-xs shadow-xl">
                              <button
                                type="button"
                                onClick={() => {
                                  setOpenMenuDocId(null);
                                  setPreviewTarget({
                                    doc_id: d.id,
                                    source_filename: d.original_filename,
                                    doc_format: d.doc_format,
                                    source_url: d.source_url,
                                    allowEdit: false,
                                  });
                                }}
                                className="flex w-full items-center gap-2 px-3 py-1.5 text-slate-700 hover:bg-slate-50"
                              >
                                <Eye className="h-3.5 w-3.5 text-slate-500" /> Preview Original
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setOpenMenuDocId(null);
                                  setPreviewTarget({
                                    doc_id: d.id,
                                    source_filename: d.original_filename,
                                    doc_format: d.doc_format,
                                    source_url: d.source_url,
                                    allowEdit: true,
                                  });
                                }}
                                className="flex w-full items-center gap-2 px-3 py-1.5 text-slate-700 hover:bg-slate-50"
                              >
                                <PenTool className="h-3.5 w-3.5 text-indigo-600" /> Review / Edit Text
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setOpenMenuDocId(null);
                                  setRenamingDoc(d);
                                  setRenameValue(d.original_filename);
                                }}
                                className="flex w-full items-center gap-2 px-3 py-1.5 text-slate-700 hover:bg-slate-50"
                              >
                                <Edit3 className="h-3.5 w-3.5 text-slate-500" /> Rename Material
                              </button>
                              <button
                                type="button"
                                onClick={() => {
                                  setOpenMenuDocId(null);
                                  setReassigningDoc(d);
                                  setReassignSubjectId(d.subject_id ?? "");
                                }}
                                className="flex w-full items-center gap-2 px-3 py-1.5 text-slate-700 hover:bg-slate-50"
                              >
                                <FolderInput className="h-3.5 w-3.5 text-sky-600" /> Change Subject
                              </button>
                              <button
                                type="button"
                                onClick={async () => {
                                  setOpenMenuDocId(null);
                                  setError(null);
                                  setNotice(null);
                                  try {
                                    const r = await api.reprocessDocument(d.id);
                                    setNotice(`Reprocessed "${d.original_filename}" (${r.reindexed_count} updated).`);
                                    await loadData();
                                  } catch (err) {
                                    setError(err instanceof ApiError ? err.message : "Reprocess failed.");
                                  }
                                }}
                                className="flex w-full items-center gap-2 px-3 py-1.5 text-slate-700 hover:bg-slate-50"
                              >
                                <RefreshCw className="h-3.5 w-3.5 text-emerald-600" /> Reprocess Material
                              </button>
                              {canRetryJob && matchedJob && (
                                <button
                                  type="button"
                                  onClick={async () => {
                                    setOpenMenuDocId(null);
                                    try {
                                      const retried = await api.retryJob(matchedJob.id);
                                      attachJobStream(
                                        retried.id,
                                        retried.thread_id,
                                        `Retry succeeded for "${d.original_filename}".`,
                                        retried.job_type
                                      );
                                    } catch (err) {
                                      setError(err instanceof ApiError ? err.message : "Retry failed.");
                                    }
                                  }}
                                  className="flex w-full items-center gap-2 px-3 py-1.5 text-indigo-700 hover:bg-indigo-50"
                                >
                                  <RotateCcw className="h-3.5 w-3.5" /> Retry Failed Job
                                </button>
                              )}
                              {canCancelJob && matchedJob && (
                                <button
                                  type="button"
                                  onClick={async () => {
                                    setOpenMenuDocId(null);
                                    try {
                                      await api.cancelJob(matchedJob.id);
                                      setNotice(`Cancelled active job for "${d.original_filename}".`);
                                      await loadData();
                                    } catch (err) {
                                      setError(err instanceof ApiError ? err.message : "Cancel failed.");
                                    }
                                  }}
                                  className="flex w-full items-center gap-2 px-3 py-1.5 text-amber-700 hover:bg-amber-50"
                                >
                                  <Square className="h-3.5 w-3.5" /> Cancel Processing
                                </button>
                              )}
                              <div className="my-1 border-t border-slate-100" />
                              <button
                                type="button"
                                onClick={() => {
                                  setOpenMenuDocId(null);
                                  setDeletingDoc(d);
                                }}
                                className="flex w-full items-center gap-2 px-3 py-1.5 font-semibold text-rose-600 hover:bg-rose-50"
                              >
                                <Trash2 className="h-3.5 w-3.5" /> Delete Material
                              </button>
                            </div>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <CitationPreviewModal
        target={previewTarget}
        onClose={() => setPreviewTarget(null)}
        onSavedReindex={() => void loadData()}
      />

      {/* Rename Material Modal */}
      {renamingDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Rename Study Material</h3>
              <button type="button" onClick={() => setRenamingDoc(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <input
              type="text"
              value={renameValue}
              onChange={(e) => setRenameValue(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setRenamingDoc(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={docActionBusy || !renameValue.trim()}
                onClick={async () => {
                  setDocActionBusy(true);
                  try {
                    await api.patchDocument(renamingDoc.id, { original_filename: renameValue.trim() });
                    setNotice(`Renamed material to "${renameValue.trim()}".`);
                    setRenamingDoc(null);
                    await loadData();
                  } catch (err) {
                    setError(err instanceof ApiError ? err.message : "Could not rename material.");
                  } finally {
                    setDocActionBusy(false);
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Check className="h-3.5 w-3.5" /> Save Name
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Reassign Subject Modal */}
      {reassigningDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Change Assigned Subject</h3>
              <button type="button" onClick={() => setReassigningDoc(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs text-slate-600">
              Move <strong>{reassigningDoc.original_filename}</strong> to a new subject scope in ChromaDB &amp; Syllabus Mapping:
            </p>
            <select
              value={reassignSubjectId}
              onChange={(e) => setReassignSubjectId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            >
              <option value="">Unassigned (General Materials)</option>
              {subjects.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.code} — {s.name}
                </option>
              ))}
            </select>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setReassigningDoc(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={docActionBusy}
                onClick={async () => {
                  setDocActionBusy(true);
                  try {
                    await api.patchDocument(reassigningDoc.id, {
                      subject_id: reassignSubjectId || null,
                      update_subject: true,
                    });
                    setNotice(`Updated subject assignment for "${reassigningDoc.original_filename}".`);
                    setReassigningDoc(null);
                    await loadData();
                  } catch (err) {
                    setError(err instanceof ApiError ? err.message : "Could not reassign subject.");
                  } finally {
                    setDocActionBusy(false);
                  }
                }}
                className="rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                Update Subject
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Delete Material Confirmation Modal */}
      {deletingDoc && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-rose-700">Delete Material?</h3>
              <button type="button" onClick={() => setDeletingDoc(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-xs leading-relaxed text-slate-700">
              Deleting <strong>{deletingDoc.original_filename}</strong> will cancel any active jobs for this item, remove its{" "}
              <strong>{deletingDoc.chunk_count}</strong> indexed vector chunks from AI retrieval, invalidate affected Smart Revision
              caches, and recalculate syllabus coverage. Historical quiz attempt scores are preserved.
            </p>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setDeletingDoc(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={docActionBusy}
                onClick={async () => {
                  setDocActionBusy(true);
                  setError(null);
                  try {
                    const res = await api.deleteDocument(deletingDoc.id);
                    setNotice(
                      `Deleted "${deletingDoc.original_filename}" (${res.deleted_chunks} chunk(s) removed; coverage refreshed).`
                    );
                    setDeletingDoc(null);
                    await loadData();
                  } catch (err) {
                    setError(err instanceof ApiError ? err.message : "Could not delete material.");
                  } finally {
                    setDocActionBusy(false);
                  }
                }}
                className="rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                {docActionBusy ? "Deleting..." : "Confirm Delete"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
