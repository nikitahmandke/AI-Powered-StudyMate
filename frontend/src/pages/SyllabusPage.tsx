import React, { useCallback, useEffect, useState } from "react";
import {
  Archive,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  Edit3,
  Eye,
  FileCheck2,
  GitMerge,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import CitationPreviewModal, { type CitationPreviewTarget } from "../components/CitationPreviewModal";
import { CompletionBar, CoverageBadge, MasteryBadge } from "../components/MetricBadges";
import type {
  SubjectImpactResponse,
  SubjectItem,
  SyllabusCoverageResponse,
  SyllabusPreviewResponse,
  SyllabusTopicDetail,
  SyllabusUnitGroup,
} from "../types/api";

export default function SyllabusPage() {
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [coverage, setCoverage] = useState<SyllabusCoverageResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [covLoading, setCovLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [expandedUnits, setExpandedUnits] = useState<Record<number, boolean>>({ 1: true });

  // Edit / Merge modal states
  const [editingTopic, setEditingTopic] = useState<SyllabusTopicDetail | null>(null);
  const [editTitle, setEditTitle] = useState("");
  const [mergingSource, setMergingSource] = useState<SyllabusTopicDetail | null>(null);
  const [mergeTargetId, setMergeTargetId] = useState("");
  const [previewTarget, setPreviewTarget] = useState<CitationPreviewTarget | null>(null);

  // New Subject form
  const [name, setName] = useState("");
  const [code, setCode] = useState("");
  const [examDate, setExamDate] = useState("");
  const [creatingSubj, setCreatingSubj] = useState(false);

  // Syllabus text / file form & Preview
  const [rawText, setRawText] = useState("");
  const [sylFile, setSylFile] = useState<File | null>(null);
  const [uploadingSyl, setUploadingSyl] = useState(false);
  const [sylPreview, setSylPreview] = useState<{ mode: "text" | "file"; data: SyllabusPreviewResponse } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Subject Edit / Archive / Delete states
  const [showArchived, setShowArchived] = useState(false);
  const [editingSubject, setEditingSubject] = useState<SubjectItem | null>(null);
  const [subjEditName, setSubjEditName] = useState("");
  const [subjEditCode, setSubjEditCode] = useState("");
  const [subjEditExam, setSubjEditExam] = useState("");
  const [subjClearExam, setSubjClearExam] = useState(false);
  const [subjEditHours, setSubjEditHours] = useState("");
  const [subjEditNotes, setSubjEditNotes] = useState("");
  const [savingSubject, setSavingSubject] = useState(false);

  const [deletingSubject, setDeletingSubject] = useState<SubjectItem | null>(null);
  const [deleteImpact, setDeleteImpact] = useState<SubjectImpactResponse | null>(null);
  const [deleteMaterialsAlso, setDeleteMaterialsAlso] = useState(false);
  const [deletingSubjLoading, setDeletingSubjLoading] = useState(false);

  const loadSubjects = useCallback(
    async (pickId?: string) => {
      try {
        const list = await api.listSubjects(showArchived);
        setSubjects(list);
        const validCurrent = list.some((s) => s.id === selectedId) ? selectedId : "";
        const target = pickId || validCurrent || list[0]?.id || "";
        setSelectedId(target);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to load subjects.");
      } finally {
        setLoading(false);
      }
    },
    [selectedId, showArchived]
  );

  const loadCoverage = useCallback(async (subjectId: string, forceRefresh = false) => {
    if (!subjectId) {
      setCoverage(null);
      return;
    }
    if (forceRefresh) {
      setRefreshing(true);
    } else {
      setCovLoading(true);
    }
    setError(null);
    const timeoutId = window.setTimeout(() => {
      setError("Mapping is taking longer than expected. Click Refresh to retry.");
      setCovLoading(false);
      setRefreshing(false);
    }, 45000);
    try {
      const rep = forceRefresh
        ? await api.refreshSubjectCoverage(subjectId)
        : await api.getSubjectCoverage(subjectId, false);
      setCoverage(rep);
      if (rep.units && rep.units.length > 0) {
        setExpandedUnits((prev) => {
          const next = { ...prev };
          if (Object.keys(next).length === 0) {
            next[rep.units![0].unit_number] = true;
          }
          return next;
        });
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) {
        setCoverage(null);
      } else {
        setError(err instanceof ApiError ? err.message : "Failed to load syllabus coverage.");
      }
    } finally {
      window.clearTimeout(timeoutId);
      setCovLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadSubjects();
  }, [loadSubjects]);

  useEffect(() => {
    if (selectedId) void loadCoverage(selectedId, false);
  }, [selectedId, loadCoverage]);

  const handleCreateSubject = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setCreatingSubj(true);
    try {
      const created = await api.createSubject({
        name: name.trim(),
        code: code.trim(),
        exam_date: examDate || null,
      });
      setName("");
      setCode("");
      setExamDate("");
      setNotice(`Subject ${created.code} (${created.name}) created.`);
      await loadSubjects(created.id);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not create subject.");
    } finally {
      setCreatingSubj(false);
    }
  };

  const handleUploadText = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedId) return;
    setError(null);
    setUploadingSyl(true);
    try {
      const rep = await api.uploadSyllabusText(selectedId, {
        source_filename: "syllabus_paste.txt",
        raw_text: rawText,
      });
      setCoverage(rep);
      setRawText("");
      setNotice(`Syllabus parsed into ${rep.units?.length ?? 1} unit(s) and mapped dynamically.`);
      await loadSubjects(selectedId);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Syllabus parsing failed.");
    } finally {
      setUploadingSyl(false);
    }
  };

  const handleUploadFile = async () => {
    if (!selectedId || !sylFile) return;
    setError(null);
    setUploadingSyl(true);
    try {
      const rep = await api.uploadSyllabusFile(selectedId, sylFile);
      setCoverage(rep);
      setSylFile(null);
      setNotice(`Syllabus parsed into ${rep.units?.length ?? 1} unit(s) and mapped dynamically.`);
      await loadSubjects(selectedId);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Syllabus file parsing failed.");
    } finally {
      setUploadingSyl(false);
    }
  };

  const handleReparse = async () => {
    if (!selectedId) return;
    setError(null);
    setRefreshing(true);
    try {
      const rep = await api.reparseSubjectSyllabus(selectedId);
      setCoverage(rep);
      setNotice(`Re-parsed cleanly into ${rep.units?.length ?? 1} unit(s) and ${rep.topics.length} hierarchical topics.`);
      await loadSubjects(selectedId);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Re-parse failed.");
    } finally {
      setRefreshing(false);
    }
  };

  const handleSaveEdit = async () => {
    if (!selectedId || !editingTopic || !editTitle.trim()) return;
    try {
      const rep = await api.updateSyllabusTopic(selectedId, editingTopic.topic_id, {
        topic_title: editTitle.trim(),
      });
      setCoverage(rep);
      setEditingTopic(null);
      setNotice("Topic updated. Click 'Re-match Materials' if you want coverage refreshed.");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not rename topic.");
    }
  };

  const handleMerge = async () => {
    if (!selectedId || !mergingSource || !mergeTargetId) return;
    try {
      const rep = await api.mergeSyllabusTopics(selectedId, mergingSource.topic_id, mergeTargetId);
      setCoverage(rep);
      setMergingSource(null);
      setMergeTargetId("");
      setNotice("Merged fragmented topic cleanly.");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not merge topics.");
    }
  };

  const handleDeleteTopic = async (topicId: string) => {
    if (!selectedId) return;
    try {
      const rep = await api.deleteSyllabusTopic(selectedId, topicId);
      setCoverage(rep);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not delete topic.");
    }
  };

  const openEditSubject = (s: SubjectItem) => {
    setEditingSubject(s);
    setSubjEditName(s.name);
    setSubjEditCode(s.code);
    setSubjEditExam(s.exam_date ?? "");
    setSubjClearExam(false);
    setSubjEditHours(s.daily_hours_pref != null ? String(s.daily_hours_pref) : "");
    setSubjEditNotes(s.notes ?? "");
  };

  const handleSaveSubject = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!editingSubject) return;
    setSavingSubject(true);
    setError(null);
    try {
      const updated = await api.updateSubject(editingSubject.id, {
        name: subjEditName.trim(),
        code: subjEditCode.trim(),
        exam_date: subjClearExam ? null : subjEditExam || null,
        clear_exam_date: subjClearExam,
        daily_hours_pref: subjEditHours ? Number(subjEditHours) : undefined,
        notes: subjEditNotes,
      });
      setEditingSubject(null);
      setNotice(`Updated subject ${updated.code} — ${updated.name}.`);
      await loadSubjects(updated.id);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not update subject.");
    } finally {
      setSavingSubject(false);
    }
  };

  const handleToggleArchive = async (s: SubjectItem) => {
    setError(null);
    try {
      const nextArch = !Boolean(s.is_archived);
      await api.updateSubject(s.id, { is_archived: nextArch });
      setNotice(`${s.code} ${nextArch ? "archived" : "restored from archive"}.`);
      await loadSubjects(nextArch && selectedId === s.id && !showArchived ? "" : s.id);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not update archive status.");
    }
  };

  const openDeleteSubject = async (s: SubjectItem) => {
    setDeletingSubject(s);
    setDeleteImpact(null);
    setDeleteMaterialsAlso(false);
    try {
      const imp = await api.getSubjectImpact(s.id);
      setDeleteImpact(imp);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not inspect subject dependencies.");
    }
  };

  const handleConfirmDeleteSubject = async () => {
    if (!deletingSubject) return;
    setDeletingSubjLoading(true);
    setError(null);
    try {
      const res = await api.deleteSubject(deletingSubject.id, deleteMaterialsAlso);
      setDeletingSubject(null);
      setDeleteImpact(null);
      setNotice(
        `Deleted subject ${deletingSubject.code}. ${
          res.delete_materials
            ? `${res.affected_documents} associated material(s) deleted.`
            : `${res.affected_documents} associated material(s) retained as unassigned.`
        }`
      );
      setCoverage(null);
      await loadSubjects("");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to delete subject.");
    } finally {
      setDeletingSubjLoading(false);
    }
  };

  const handlePreviewSyllabus = async (kind: "text" | "file") => {
    if (!selectedId) return;
    setError(null);
    setUploadingSyl(true);
    try {
      const data =
        kind === "text"
          ? await api.previewSyllabusText(selectedId, { source_filename: "syllabus_paste.txt", raw_text: rawText })
          : await api.previewSyllabusFile(selectedId, sylFile!);
      setSylPreview({ mode: kind, data });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Syllabus preview failed.");
    } finally {
      setUploadingSyl(false);
    }
  };

  const handleApplyPreviewedSyllabus = async () => {
    if (!sylPreview) return;
    const mode = sylPreview.mode;
    setSylPreview(null);
    if (mode === "text") {
      await handleUploadText({ preventDefault: () => {} } as React.FormEvent);
    } else {
      await handleUploadFile();
    }
  };

  const toggleUnit = (uNum: number) => {
    setExpandedUnits((prev) => ({ ...prev, [uNum]: !prev[uNum] }));
  };

  const unitGroups: SyllabusUnitGroup[] = coverage?.units?.length
    ? coverage.units
    : (() => {
        if (!coverage?.topics?.length) return [];
        const map = new Map<number, SyllabusTopicDetail[]>();
        for (const t of coverage.topics) {
          const arr = map.get(t.unit_number) || [];
          arr.push(t);
          map.set(t.unit_number, arr);
        }
        return Array.from(map.entries()).map(([uNum, list]) => ({
          unit_number: uNum,
          unit_title: list[0].unit_title,
          topic_count: list.length,
          subtopic_count: 0,
          coverage_pct:
            ((list.filter((x) => x.material_coverage_status === "covered").length +
              0.5 * list.filter((x) => x.material_coverage_status === "partial").length) /
              Math.max(1, list.length)) *
            100,
          completion_pct: list.reduce((acc, x) => acc + x.study_completion_pct, 0) / Math.max(1, list.length),
          mastery_summary: "Not Assessed",
          topics: list,
        }));
      })();

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Subjects &amp; Hierarchical Syllabus Mapping</h1>
        <p className="mt-1 text-sm text-slate-500">
          Organizes any academic syllabus into Subject &rarr; Unit &rarr; Main Topic &rarr; Subtopic while keeping material
          availability, study completion, and assessment mastery strictly separate.
        </p>
      </div>

      {error && (
        <div className="flex items-center justify-between rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">
          <span>{error}</span>
          {selectedId && (
            <button
              onClick={() => void loadCoverage(selectedId, true)}
              className="rounded-md bg-rose-700 px-2.5 py-1 font-semibold text-white hover:bg-rose-800"
            >
              Retry
            </button>
          )}
        </div>
      )}
      {notice && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3.5 text-xs text-emerald-800">{notice}</div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Create Subject + Subject List */}
        <div className="space-y-4">
          <form onSubmit={handleCreateSubject} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <h2 className="mb-3 flex items-center gap-2 text-sm font-bold text-slate-900">
              <Plus className="h-4 w-4 text-indigo-600" /> Add Subject
            </h2>
            <div className="space-y-2.5">
              <input
                type="text"
                required
                placeholder="Subject Name (e.g., Ethical Hacking)"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
              />
              <div className="grid grid-cols-2 gap-2">
                <input
                  type="text"
                  required
                  placeholder="Code (EH)"
                  value={code}
                  onChange={(e) => setCode(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs uppercase focus:border-indigo-500 focus:outline-none"
                />
                <input
                  type="date"
                  value={examDate}
                  onChange={(e) => setExamDate(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <button
                type="submit"
                disabled={creatingSubj}
                className="w-full rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                {creatingSubj ? "Creating..." : "Create Subject"}
              </button>
            </div>
          </form>

          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="mb-3 flex items-center justify-between gap-2">
              <h2 className="text-sm font-bold text-slate-900">Your Subjects ({subjects.length})</h2>
              <label className="flex cursor-pointer items-center gap-1 text-[11px] text-slate-500">
                <input
                  type="checkbox"
                  checked={showArchived}
                  onChange={(e) => setShowArchived(e.target.checked)}
                  className="rounded border-slate-300 text-indigo-600"
                />
                Show archived
              </label>
            </div>
            {loading ? (
              <p className="text-xs text-slate-500">Loading...</p>
            ) : subjects.length === 0 ? (
              <p className="text-xs text-slate-500">Create your first subject above.</p>
            ) : (
              <div className="space-y-2">
                {subjects.map((s) => (
                  <div
                    key={s.id}
                    onClick={() => setSelectedId(s.id)}
                    className={`cursor-pointer rounded-lg border px-3 py-2.5 text-left text-xs transition ${
                      selectedId === s.id
                        ? "border-indigo-500 bg-indigo-50 text-indigo-950"
                        : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0 flex-1">
                        <p className="truncate font-bold">
                          {s.code} — {s.name}
                          {s.is_archived && (
                            <span className="ml-1.5 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold text-slate-600">
                              Archived
                            </span>
                          )}
                        </p>
                        <p className="text-[11px] text-slate-500">
                          {s.topic_count} topics
                          {s.exam_date ? ` • Exam: ${s.exam_date}` : ""}
                          {s.daily_hours_pref ? ` • ${s.daily_hours_pref}h/day` : ""}
                        </p>
                      </div>
                      <span className="font-mono font-semibold text-sky-700">{s.material_coverage_pct.toFixed(0)}%</span>
                    </div>
                    <div className="mt-2 flex items-center justify-end gap-1.5 border-t border-slate-100 pt-1.5 text-[11px]">
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          openEditSubject(s);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-0.5 font-medium text-slate-600 hover:border-indigo-300 hover:text-indigo-700"
                      >
                        <Edit3 className="h-3 w-3" /> Edit
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void handleToggleArchive(s);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-slate-200 bg-white px-2 py-0.5 font-medium text-slate-600 hover:border-amber-300 hover:text-amber-700"
                      >
                        <Archive className="h-3 w-3" /> {s.is_archived ? "Restore" : "Archive"}
                      </button>
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void openDeleteSubject(s);
                        }}
                        className="inline-flex items-center gap-1 rounded border border-rose-200 bg-white px-2 py-0.5 font-medium text-rose-600 hover:bg-rose-50"
                      >
                        <Trash2 className="h-3 w-3" /> Delete
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Syllabus Upload + Collapsible Hierarchical Unit Tree */}
        <div className="space-y-4 lg:col-span-2">
          {selectedId ? (
            <>
              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <h2 className="mb-3 flex items-center gap-2 text-sm font-bold text-slate-900">
                  <Upload className="h-4 w-4 text-indigo-600" /> Upload or Paste Syllabus
                </h2>
                <form onSubmit={handleUploadText} className="space-y-3">
                  <textarea
                    rows={3}
                    required
                    minLength={10}
                    value={rawText}
                    onChange={(e) => setRawText(e.target.value)}
                    placeholder={"UNIT 1: Introduction\nTopic A, Topic B\nUNIT 2: Core Methods\nTopic C: Subtopic 1, Subtopic 2"}
                    className="w-full rounded-lg border border-slate-300 p-3 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                  />
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        disabled={uploadingSyl || rawText.trim().length < 10}
                        onClick={() => void handlePreviewSyllabus("text")}
                        className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-indigo-300 bg-indigo-50 px-3 py-2 text-xs font-semibold text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
                      >
                        <Eye className="h-3.5 w-3.5" /> Preview Parse
                      </button>
                      <button
                        type="submit"
                        disabled={uploadingSyl}
                        className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {uploadingSyl && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                        Parse &amp; Apply Text
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="file"
                        accept=".pdf,.docx,.txt"
                        onChange={(e) => setSylFile(e.target.files?.[0] ?? null)}
                        className="text-xs text-slate-600 file:mr-2 file:rounded-md file:border-0 file:bg-slate-100 file:px-2.5 file:py-1 file:text-xs file:font-semibold"
                      />
                      <button
                        type="button"
                        disabled={!sylFile || uploadingSyl}
                        onClick={() => void handlePreviewSyllabus("file")}
                        className="rounded-lg border border-indigo-300 bg-indigo-50 px-2.5 py-1.5 text-xs font-semibold text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
                      >
                        Preview File
                      </button>
                      <button
                        type="button"
                        disabled={!sylFile || uploadingSyl}
                        onClick={() => void handleUploadFile()}
                        className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                      >
                        Upload File
                      </button>
                    </div>
                  </div>
                </form>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <BookOpen className="h-4 w-4 text-sky-600" />
                      <h2 className="text-sm font-bold text-slate-900">Unit-wise Syllabus Hierarchy &amp; Coverage</h2>
                    </div>
                    {coverage && (
                      <p className="mt-1 text-[11px] text-slate-500">
                        {unitGroups.length} Units &bull; Covered: {coverage.covered_count} &bull; Partial:{" "}
                        {coverage.partial_count} &bull; Missing: {coverage.missing_count}
                      </p>
                    )}
                  </div>
                  {coverage && (
                    <div className="flex flex-wrap items-center gap-2 text-xs">
                      <span className="rounded-md bg-sky-50 px-2.5 py-1 font-semibold text-sky-800">
                        Coverage: {coverage.material_coverage_pct.toFixed(1)}%
                      </span>
                      <button
                        onClick={() => void handleReparse()}
                        disabled={refreshing}
                        className="rounded-md border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                        title="Re-parse stored syllabus with clean hierarchy builder"
                      >
                        Re-parse Structure
                      </button>
                      <button
                        onClick={() => void loadCoverage(selectedId, true)}
                        disabled={refreshing}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                        title="Re-match uploaded study materials"
                      >
                        <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
                        {refreshing ? "Matching..." : "Re-match"}
                      </button>
                    </div>
                  )}
                </div>

                {covLoading ? (
                  <div className="flex items-center gap-2 py-8 text-xs text-slate-500">
                    <Loader2 className="h-4 w-4 animate-spin text-indigo-600" /> Loading syllabus hierarchy...
                  </div>
                ) : !coverage ? (
                  <p className="rounded-lg bg-slate-50 p-4 text-xs text-slate-500">
                    No syllabus uploaded for this subject yet. Paste topics or upload a PDF/DOCX/TXT syllabus above.
                  </p>
                ) : (
                  <div className="space-y-3">
                    {unitGroups.map((unit) => {
                      const isOpen = Boolean(expandedUnits[unit.unit_number]);
                      const mainTopics = unit.topics.filter((t) => !t.parent_topic_id);
                      const subsByParent = new Map<string, SyllabusTopicDetail[]>();
                      for (const t of unit.topics) {
                        if (t.parent_topic_id) {
                          const arr = subsByParent.get(t.parent_topic_id) || [];
                          arr.push(t);
                          subsByParent.set(t.parent_topic_id, arr);
                        }
                      }

                      return (
                        <div key={unit.unit_number} className="overflow-hidden rounded-xl border border-slate-200">
                          <button
                            type="button"
                            onClick={() => toggleUnit(unit.unit_number)}
                            className="flex w-full flex-wrap items-center justify-between gap-2 bg-slate-50 px-4 py-3 text-left transition hover:bg-slate-100"
                          >
                            <div className="flex items-center gap-2">
                              {isOpen ? (
                                <ChevronDown className="h-4 w-4 text-slate-500" />
                              ) : (
                                <ChevronRight className="h-4 w-4 text-slate-500" />
                              )}
                              <div>
                                <p className="text-xs font-bold text-slate-900">
                                  Unit {unit.unit_number}: {unit.unit_title}
                                </p>
                                <p className="text-[11px] text-slate-500">
                                  {unit.topic_count} main topic{unit.topic_count === 1 ? "" : "s"}
                                  {unit.subtopic_count > 0 ? ` • ${unit.subtopic_count} subtopics` : ""}
                                </p>
                              </div>
                            </div>

                            <div className="flex flex-wrap items-center gap-2 text-[11px]">
                              <span
                                className={`rounded-full px-2.5 py-0.5 font-semibold ${
                                  unit.coverage_pct >= 65
                                    ? "bg-emerald-100 text-emerald-800"
                                    : unit.coverage_pct > 0
                                    ? "bg-amber-100 text-amber-800"
                                    : "bg-slate-200 text-slate-700"
                                }`}
                              >
                                Materials: {unit.coverage_pct.toFixed(0)}%
                              </span>
                              <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-semibold text-indigo-800">
                                Studied: {unit.completion_pct.toFixed(0)}%
                              </span>
                              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-medium text-slate-700">
                                Mastery: {unit.mastery_summary}
                              </span>
                            </div>
                          </button>

                          {isOpen && (
                            <div className="divide-y divide-slate-100 bg-white">
                              {mainTopics.map((topic) => {
                                const children = subsByParent.get(topic.topic_id) || [];
                                return (
                                  <div key={topic.topic_id} className="px-4 py-3">
                                    <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                                      <div className="flex-1">
                                        <p className="text-xs font-semibold text-slate-900">{topic.topic_title}</p>
                                        {topic.evidence && topic.evidence.length > 0 && (
                                          <div className="mt-1 flex flex-wrap gap-1.5">
                                            {topic.evidence.map((ev, idx) => (
                                              <button
                                                type="button"
                                                key={`${topic.topic_id}-ev-${idx}`}
                                                onClick={() =>
                                                  ev.doc_id
                                                    ? setPreviewTarget({
                                                        doc_id: ev.doc_id,
                                                        source_filename: ev.filename,
                                                        doc_format: ev.doc_format ?? undefined,
                                                        reference_label: ev.ref_label,
                                                        page_number: ev.page_number,
                                                        start_sec: ev.start_sec,
                                                        source_url: ev.source_url,
                                                        allowEdit: false,
                                                      })
                                                    : undefined
                                                }
                                                className="inline-flex items-center gap-1 rounded bg-sky-50 px-1.5 py-0.5 text-[10px] text-sky-800 hover:bg-sky-100"
                                              >
                                                <FileCheck2 className="h-3 w-3" />
                                                {ev.filename} ({ev.ref_label})
                                              </button>
                                            ))}
                                          </div>
                                        )}
                                      </div>

                                      <div className="flex flex-wrap items-center gap-2">
                                        <CoverageBadge
                                          status={topic.material_coverage_status}
                                          score={topic.material_coverage_score}
                                        />
                                        <div className="w-20">
                                          <CompletionBar pct={topic.study_completion_pct} />
                                        </div>
                                        <MasteryBadge status={topic.mastery_status} score={topic.mastery_score} />

                                        <button
                                          type="button"
                                          onClick={() => {
                                            setEditingTopic(topic);
                                            setEditTitle(topic.topic_title);
                                          }}
                                          title="Rename topic"
                                          className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                                        >
                                          <Edit3 className="h-3.5 w-3.5" />
                                        </button>
                                        <button
                                          type="button"
                                          onClick={() => {
                                            setMergingSource(topic);
                                            setMergeTargetId("");
                                          }}
                                          title="Merge into another topic"
                                          className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                                        >
                                          <GitMerge className="h-3.5 w-3.5" />
                                        </button>
                                        <button
                                          type="button"
                                          onClick={() => void handleDeleteTopic(topic.topic_id)}
                                          title="Remove topic"
                                          className="rounded p-1 text-slate-400 hover:bg-rose-50 hover:text-rose-700"
                                        >
                                          <Trash2 className="h-3.5 w-3.5" />
                                        </button>
                                      </div>
                                    </div>

                                    {children.length > 0 && (
                                      <div className="mt-2.5 ml-4 space-y-2 border-l-2 border-indigo-100 pl-3">
                                        {children.map((sub) => (
                                          <div
                                            key={sub.topic_id}
                                            className="flex flex-col gap-1.5 rounded-md bg-slate-50/70 px-2.5 py-2 sm:flex-row sm:items-center sm:justify-between"
                                          >
                                            <div>
                                              <p className="text-[11px] font-medium text-slate-800">{sub.topic_title}</p>
                                              {sub.evidence && sub.evidence.length > 0 && (
                                                <div className="mt-0.5 flex flex-wrap gap-1">
                                                  {sub.evidence.slice(0, 2).map((ev, eIdx) => (
                                                    <span
                                                      key={`${sub.topic_id}-ev-${eIdx}`}
                                                      className="rounded bg-white px-1.5 py-0.5 text-[10px] text-slate-600 ring-1 ring-slate-200"
                                                    >
                                                      {ev.filename} &bull; {ev.ref_label}
                                                    </span>
                                                  ))}
                                                </div>
                                              )}
                                            </div>
                                            <div className="flex items-center gap-2">
                                              <CoverageBadge
                                                status={sub.material_coverage_status}
                                                score={sub.material_coverage_score}
                                              />
                                              <MasteryBadge status={sub.mastery_status} score={sub.mastery_score} />
                                              <button
                                                type="button"
                                                onClick={() => {
                                                  setEditingTopic(sub);
                                                  setEditTitle(sub.topic_title);
                                                }}
                                                className="rounded p-0.5 text-slate-400 hover:text-slate-700"
                                              >
                                                <Edit3 className="h-3 w-3" />
                                              </button>
                                            </div>
                                          </div>
                                        ))}
                                      </div>
                                    )}
                                  </div>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
              Select or create a subject on the left to manage its syllabus.
            </div>
          )}
        </div>
      </div>

      {/* Inline Rename Modal */}
      {editingTopic && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
          <div className="w-full max-w-md rounded-xl bg-white p-5 shadow-xl">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Rename Syllabus Topic</h3>
              <button onClick={() => setEditingTopic(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <input
              type="text"
              value={editTitle}
              onChange={(e) => setEditTitle(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-indigo-500 focus:outline-none"
            />
            <div className="mt-4 flex justify-end gap-2">
              <button
                onClick={() => setEditingTopic(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                onClick={() => void handleSaveEdit()}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                <Check className="h-3.5 w-3.5" /> Save
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Merge Fragmented Topic Modal */}
      {mergingSource && coverage && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
          <div className="w-full max-w-md rounded-xl bg-white p-5 shadow-xl">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Merge &ldquo;{mergingSource.topic_title}&rdquo;</h3>
              <button onClick={() => setMergingSource(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="mb-2 text-xs text-slate-600">Select the target topic to merge into:</p>
            <select
              value={mergeTargetId}
              onChange={(e) => setMergeTargetId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
            >
              <option value="">Choose target topic...</option>
              {coverage.topics
                .filter((t) => t.topic_id !== mergingSource.topic_id)
                .map((t) => (
                  <option key={t.topic_id} value={t.topic_id}>
                    Unit {t.unit_number}: {t.topic_title}
                  </option>
                ))}
            </select>
            <div className="mt-4 flex justify-end gap-2">
              <button
                onClick={() => setMergingSource(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                disabled={!mergeTargetId}
                onClick={() => void handleMerge()}
                className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                Merge Topic
              </button>
            </div>
          </div>
        </div>
      )}

      <CitationPreviewModal target={previewTarget} onClose={() => setPreviewTarget(null)} />

      {/* Edit Subject Modal */}
      {editingSubject && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <form onSubmit={handleSaveSubject} className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-slate-900">Edit Subject Metadata</h3>
              <button type="button" onClick={() => setEditingSubject(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">Subject Name</label>
              <input
                type="text"
                required
                value={subjEditName}
                onChange={(e) => setSubjEditName(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
            </div>
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">Subject Code</label>
                <input
                  type="text"
                  required
                  value={subjEditCode}
                  onChange={(e) => setSubjEditCode(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs uppercase"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-slate-600">Daily Hours Pref</label>
                <input
                  type="number"
                  min={0.5}
                  max={16}
                  step={0.5}
                  placeholder="e.g. 2.5"
                  value={subjEditHours}
                  onChange={(e) => setSubjEditHours(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
                />
              </div>
            </div>
            <div>
              <div className="mb-1 flex items-center justify-between">
                <label className="text-xs font-medium text-slate-600">Exam Date</label>
                <label className="flex items-center gap-1 text-[11px] text-slate-500">
                  <input
                    type="checkbox"
                    checked={subjClearExam}
                    onChange={(e) => setSubjClearExam(e.target.checked)}
                    className="rounded border-slate-300"
                  />
                  Clear exam date
                </label>
              </div>
              <input
                type="date"
                disabled={subjClearExam}
                value={subjEditExam}
                onChange={(e) => setSubjEditExam(e.target.value)}
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs disabled:bg-slate-50"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-600">Study Preferences / Notes</label>
              <textarea
                rows={2}
                value={subjEditNotes}
                onChange={(e) => setSubjEditNotes(e.target.value)}
                placeholder="Focus areas, reference textbook, exam weightage..."
                className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
              />
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEditingSubject(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={savingSubject}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Check className="h-3.5 w-3.5" /> {savingSubject ? "Saving..." : "Save Changes"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Delete Subject Confirmation Modal */}
      {deletingSubject && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="w-full max-w-md space-y-3 rounded-xl bg-white p-5 shadow-xl">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-rose-700">
                Delete Subject &ldquo;{deletingSubject.code} — {deletingSubject.name}&rdquo;?
              </h3>
              <button type="button" onClick={() => setDeletingSubject(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>

            {deleteImpact ? (
              <div className="space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
                <p className="font-semibold text-slate-900">Associated records that will be affected:</p>
                <div className="grid grid-cols-2 gap-1.5 text-[11px]">
                  <span>Materials: <strong>{deleteImpact.documents_count}</strong></span>
                  <span>Syllabi: <strong>{deleteImpact.syllabi_count}</strong></span>
                  <span>Topics: <strong>{deleteImpact.topics_count}</strong></span>
                  <span>Study Tasks: <strong>{deleteImpact.study_tasks_count}</strong></span>
                  <span>Revision Packs: <strong>{deleteImpact.revision_artifacts_count}</strong></span>
                  <span>Mastery Records: <strong>{deleteImpact.mastery_records_count}</strong></span>
                  <span>Quizzes Linked: <strong>{deleteImpact.quizzes_count}</strong></span>
                  <span>Chat Sessions: <strong>{deleteImpact.chat_sessions_count}</strong></span>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Checking affected records...</p>
            )}

            <div className="space-y-2 rounded-lg border border-slate-200 p-3 text-xs">
              <p className="font-semibold text-slate-800">What should happen to uploaded materials?</p>
              <label className="flex cursor-pointer items-center gap-2 text-slate-700">
                <input
                  type="radio"
                  name="delMats"
                  checked={!deleteMaterialsAlso}
                  onChange={() => setDeleteMaterialsAlso(false)}
                />
                Retain materials as unassigned (recommended)
              </label>
              <label className="flex cursor-pointer items-center gap-2 text-rose-700">
                <input
                  type="radio"
                  name="delMats"
                  checked={deleteMaterialsAlso}
                  onChange={() => setDeleteMaterialsAlso(true)}
                />
                Permanently delete associated materials &amp; vector chunks too
              </label>
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setDeletingSubject(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deletingSubjLoading}
                onClick={() => void handleConfirmDeleteSubject()}
                className="rounded-lg bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-rose-700 disabled:opacity-50"
              >
                {deletingSubjLoading ? "Deleting..." : "Confirm Delete Subject"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Syllabus Preview & Progress Preservation Confirmation Modal */}
      {sylPreview && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4">
          <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl bg-white shadow-xl">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-bold text-slate-900">Syllabus Parse Preview — {sylPreview.data.source_filename}</h3>
                <p className="text-[11px] text-slate-500">
                  {sylPreview.data.units.length} Unit(s) • {sylPreview.data.total_main_topics} Main Topics •{" "}
                  {sylPreview.data.total_subtopics} Subtopics
                  {sylPreview.data.has_existing_syllabus
                    ? ` • Preserving ${sylPreview.data.preserved_topics_count} existing topic(s), +${sylPreview.data.new_topics_count} new, -${sylPreview.data.removed_topics_count} removed`
                    : ""}
                </p>
              </div>
              <button type="button" onClick={() => setSylPreview(null)} className="text-slate-400 hover:text-slate-700">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="flex-1 space-y-2.5 overflow-y-auto p-5 text-xs">
              {sylPreview.data.units.map((u) => (
                <div key={u.unit_number} className="rounded-lg border border-slate-200 p-3">
                  <p className="font-bold text-slate-900">
                    Unit {u.unit_number}: {u.unit_title}
                  </p>
                  <ul className="mt-1.5 space-y-1 pl-4">
                    {u.topics.map((t, idx) => (
                      <li key={idx}>
                        <span className="font-medium text-slate-800">{t.topic_title}</span>{" "}
                        {sylPreview.data.has_existing_syllabus && (
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              t.preserved ? "bg-emerald-100 text-emerald-700" : "bg-sky-100 text-sky-700"
                            }`}
                          >
                            {t.preserved ? "progress preserved" : "new"}
                          </span>
                        )}
                        {t.subtopics.length > 0 && (
                          <p className="text-[11px] text-slate-500">
                            Subtopics: {t.subtopics.map((st) => st.topic_title).join(", ")}
                          </p>
                        )}
                      </li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
            <div className="flex justify-end gap-2 border-t border-slate-200 px-5 py-3">
              <button
                type="button"
                onClick={() => setSylPreview(null)}
                className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs text-slate-600"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => void handleApplyPreviewedSyllabus()}
                className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                Confirm &amp; Apply Syllabus
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
