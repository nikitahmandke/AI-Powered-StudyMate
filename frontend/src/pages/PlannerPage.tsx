import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  BookOpen,
  CalendarClock,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileWarning,
  Info,
  Loader2,
  Sparkles,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import type { StudyPlanResponse, StudyTaskItem, SubjectItem } from "../types/api";

const TASK_BADGE: Record<string, { label: string; cls: string }> = {
  learn: { label: "Learn", cls: "bg-indigo-100 text-indigo-800" },
  study: { label: "Learn", cls: "bg-indigo-100 text-indigo-800" },
  practice: { label: "Practice", cls: "bg-sky-100 text-sky-800" },
  revision: { label: "Revise", cls: "bg-amber-100 text-amber-800" },
  revise: { label: "Revise", cls: "bg-amber-100 text-amber-800" },
  assess: { label: "Assess", cls: "bg-emerald-100 text-emerald-800" },
  quiz: { label: "Assess", cls: "bg-emerald-100 text-emerald-800" },
};

export default function PlannerPage() {
  const [plan, setPlan] = useState<StudyPlanResponse | null>(null);
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [subjectId, setSubjectId] = useState<string>("");
  const [examDateInput, setExamDateInput] = useState<string>("");
  const [dailyHours, setDailyHours] = useState(2.5);
  const [selectedUnits, setSelectedUnits] = useState<number[]>([]);
  const [viewMode, setViewMode] = useState<"daily" | "weekly" | "unit">("daily");
  const [filterType, setFilterType] = useState<"all" | "learn" | "practice" | "revision" | "assess">("all");
  const [expandedTaskId, setExpandedTaskId] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [replanning, setReplanning] = useState(false);
  const [completingId, setCompletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadPlan = useCallback(async () => {
    try {
      const [data, sList] = await Promise.all([api.getActivePlan(), api.listSubjects()]);
      setPlan(data);
      setSubjects(sList);
      if (data.daily_hours) setDailyHours(data.daily_hours);
      if (!subjectId && sList.length > 0) {
        setSubjectId(sList[0].id);
        setExamDateInput(sList[0].exam_date ?? "");
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load active study plan.");
    } finally {
      setLoading(false);
    }
  }, [subjectId]);

  useEffect(() => {
    void loadPlan();
  }, [loadPlan]);

  const handleSubjectSelect = (newId: string) => {
    setSubjectId(newId);
    setSelectedUnits([]);
    const s = subjects.find((x) => x.id === newId);
    setExamDateInput(s?.exam_date ?? "");
  };

  const handleReplan = async () => {
    setError(null);
    setNotice(null);
    setReplanning(true);
    try {
      const updated = await api.replan({
        daily_hours: dailyHours,
        subject_id: subjectId || null,
        unit_numbers: selectedUnits.length > 0 ? selectedUnits : null,
        exam_date: subjectId && examDateInput ? examDateInput : null,
        horizon_days: 14,
      });
      setPlan(updated);
      setNotice("Study schedule regenerated cleanly from your syllabus hierarchy, material coverage, and quiz history.");
      const sList = await api.listSubjects();
      setSubjects(sList);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Replanning failed.");
    } finally {
      setReplanning(false);
    }
  };

  const handleComplete = async (taskId: string) => {
    setCompletingId(taskId);
    setError(null);
    try {
      const res = await api.completeTask(taskId);
      setNotice(`Task marked complete — study completion updated to ${res.study_completion_pct.toFixed(0)}%. (Mastery updates through quizzes.)`);
      await loadPlan();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to complete task.");
    } finally {
      setCompletingId(null);
    }
  };

  const availableUnits = useMemo(() => {
    const uSet = new Set<number>();
    for (const t of plan?.tasks ?? []) {
      if (!subjectId || t.subject_id === subjectId) {
        uSet.add(t.unit_number);
      }
    }
    return Array.from(uSet).sort((a, b) => a - b);
  }, [plan, subjectId]);

  const filteredTasks = useMemo(() => {
    return (plan?.tasks ?? []).filter((t) => {
      if (subjectId && t.subject_id && t.subject_id !== subjectId) return false;
      if (selectedUnits.length > 0 && !selectedUnits.includes(t.unit_number)) return false;
      if (filterType === "all") return true;
      if (filterType === "learn") return t.task_type === "learn" || t.task_type === "study";
      if (filterType === "assess") return t.task_type === "assess" || t.task_type === "quiz";
      if (filterType === "revision") return t.task_type === "revision" || t.task_type === "revise";
      return t.task_type === filterType;
    });
  }, [plan, subjectId, selectedUnits, filterType]);

  const groupedSections = useMemo(() => {
    const groups = new Map<string, { label: string; totalMins: number; items: StudyTaskItem[] }>();
    for (const t of filteredTasks) {
      let key = t.scheduled_date;
      let label = t.scheduled_date;
      if (viewMode === "unit") {
        key = `unit-${t.unit_number}`;
        label = `Unit ${t.unit_number}${t.unit_title ? `: ${t.unit_title}` : ""}`;
      } else if (viewMode === "weekly") {
        const dt = new Date(`${t.scheduled_date}T00:00:00`);
        const dayOfWeek = dt.getDay();
        const monday = new Date(dt);
        monday.setDate(dt.getDate() - ((dayOfWeek + 6) % 7));
        const wkKey = monday.toISOString().slice(0, 10);
        key = wkKey;
        label = `Week of ${wkKey}`;
      }
      const g = groups.get(key) || { label, totalMins: 0, items: [] };
      g.items.push(t);
      g.totalMins += t.duration_mins;
      groups.set(key, g);
    }
    return Array.from(groups.values());
  }, [filteredTasks, viewMode]);

  const selectedSubjObj = subjects.find((s) => s.id === subjectId);

  return (
    <div className="space-y-5">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Personalized Study Planner</h1>
          <p className="mt-1 text-sm text-slate-500">
            Schedules unit-grouped Learn, Practice, Revise, and Assess sessions within your daily study budget and exam deadlines.
          </p>
        </div>

        {selectedSubjObj?.exam_date && (
          <div className="inline-flex items-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-800">
            <CalendarClock className="h-4 w-4" /> Exam: {selectedSubjObj.exam_date}
          </div>
        )}
      </div>

      {/* Planner Controls */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:grid-cols-2 lg:grid-cols-5">
        <div>
          <label className="mb-1 block text-[11px] font-semibold text-slate-600">Subject</label>
          <select
            value={subjectId}
            onChange={(e) => handleSubjectSelect(e.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
          >
            <option value="">All Subjects</option>
            {subjects.map((s) => (
              <option key={s.id} value={s.id}>
                {s.code} — {s.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-[11px] font-semibold text-slate-600">Exam Date</label>
          <input
            type="date"
            disabled={!subjectId}
            value={examDateInput}
            onChange={(e) => setExamDateInput(e.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs disabled:bg-slate-50"
          />
        </div>

        <div>
          <label className="mb-1 block text-[11px] font-semibold text-slate-600">Daily Study Hours</label>
          <input
            type="number"
            min={0.5}
            max={16}
            step={0.5}
            value={dailyHours}
            onChange={(e) => setDailyHours(Number(e.target.value))}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs font-mono"
          />
        </div>

        <div>
          <label className="mb-1 block text-[11px] font-semibold text-slate-600">Schedule View</label>
          <div className="flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            {(["daily", "weekly", "unit"] as const).map((vm) => (
              <button
                key={vm}
                type="button"
                onClick={() => setViewMode(vm)}
                className={`flex-1 rounded-md py-1.5 font-semibold capitalize transition ${
                  viewMode === vm ? "bg-white text-indigo-700 shadow-sm" : "text-slate-600"
                }`}
              >
                {vm}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-end">
          <button
            onClick={() => void handleReplan()}
            disabled={replanning}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {replanning ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            {replanning ? "Planning..." : "Update / Replan"}
          </button>
        </div>
      </div>

      {availableUnits.length > 1 && (
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          <span className="font-semibold text-slate-500 mr-1">Units:</span>
          <button
            type="button"
            onClick={() => setSelectedUnits([])}
            className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
              selectedUnits.length === 0 ? "bg-indigo-600 text-white" : "bg-white border border-slate-200 text-slate-600"
            }`}
          >
            All Units
          </button>
          {availableUnits.map((u) => {
            const active = selectedUnits.includes(u);
            return (
              <button
                key={u}
                type="button"
                onClick={() =>
                  setSelectedUnits((prev) => (prev.includes(u) ? prev.filter((x) => x !== u) : [...prev, u]))
                }
                className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                  active ? "bg-indigo-600 text-white" : "bg-white border border-slate-200 text-slate-600"
                }`}
              >
                Unit {u}
              </button>
            );
          })}
        </div>
      )}

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}
      {notice && (
        <div className="flex items-center gap-2 rounded-xl border border-teal-200 bg-teal-50 p-3.5 text-xs font-medium text-teal-900">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-teal-600" />
          <span>{notice}</span>
        </div>
      )}

      {plan?.time_budget_warning && (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-950">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
          <span>{plan.time_budget_warning}</span>
        </div>
      )}

      {plan?.cold_start_notice && (
        <div className="flex items-start gap-2.5 rounded-xl border border-sky-200 bg-sky-50 p-4 text-xs text-sky-900">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-600" />
          <span>{plan.cold_start_notice}</span>
        </div>
      )}

      {/* Task Type Filters + Workload Summary */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="inline-flex flex-wrap rounded-lg border border-slate-200 bg-white p-1 text-xs">
          {(
            [
              { id: "all", label: "All Tasks" },
              { id: "learn", label: "Learn" },
              { id: "practice", label: "Practice" },
              { id: "revision", label: "Revise" },
              { id: "assess", label: "Assess" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              onClick={() => setFilterType(tab.id)}
              className={`rounded-md px-3 py-1.5 font-semibold transition ${
                filterType === tab.id ? "bg-indigo-600 text-white" : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <span className="text-xs text-slate-500">
          {filteredTasks.length} scheduled sessions
          {plan?.total_required_hours !== undefined ? ` • ~${plan.total_required_hours}h remaining` : ""}
        </span>
      </div>

      {loading ? (
        <div className="flex items-center gap-2 py-12 text-xs text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-indigo-600" /> Loading study schedule...
        </div>
      ) : groupedSections.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
          <CalendarClock className="mx-auto mb-2 h-8 w-8 text-slate-300" />
          No scheduled sessions match your current filter. Click &ldquo;Update / Replan&rdquo; to build your study calendar.
        </div>
      ) : (
        <div className="space-y-5">
          {groupedSections.map((group) => (
            <div key={group.label} className="space-y-2.5">
              <div className="flex items-center justify-between border-b border-slate-200 pb-1.5">
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-600">{group.label}</h2>
                <span className="text-[11px] font-medium text-slate-500">{group.totalMins} mins total</span>
              </div>

              {group.items.map((task) => {
                const expanded = expandedTaskId === task.id;
                const badge = TASK_BADGE[task.task_type] ?? { label: task.task_type, cls: "bg-slate-100 text-slate-700" };
                const isMissingMat = task.material_coverage_status === "missing";

                return (
                  <div key={task.id} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
                    <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
                      <div className="space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase ${badge.cls}`}>
                            {badge.label}
                          </span>
                          <span className="font-mono text-xs text-slate-500">{task.scheduled_date}</span>
                          <span className="text-xs font-medium text-slate-600">&bull; {task.duration_mins} min</span>
                          {isMissingMat && (
                            <span className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-700">
                              <FileWarning className="h-3 w-3" /> Materials Missing
                            </span>
                          )}
                        </div>

                        <h3 className="text-sm font-bold text-slate-900">
                          Unit {task.unit_number}: {task.topic_title}
                        </h3>

                        {task.grouped_subtopics && task.grouped_subtopics.length > 0 && (
                          <p className="text-[11px] text-slate-500">
                            Covers: {task.grouped_subtopics.slice(0, 6).join(", ")}
                            {task.grouped_subtopics.length > 6 ? ` (+${task.grouped_subtopics.length - 6} more)` : ""}
                          </p>
                        )}

                        {!isMissingMat && task.supporting_materials && task.supporting_materials.length > 0 ? (
                          <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                            {task.supporting_materials.slice(0, 2).map((m, idx) => (
                              <Link
                                key={idx}
                                to="/materials"
                                className="inline-flex items-center gap-1 rounded bg-sky-50 px-2 py-0.5 text-[10px] font-medium text-sky-800 hover:bg-sky-100"
                              >
                                <BookOpen className="h-3 w-3" /> {m.filename} ({m.ref_label})
                              </Link>
                            ))}
                          </div>
                        ) : isMissingMat ? (
                          <Link to="/materials" className="inline-block text-[11px] font-medium text-indigo-600 hover:underline">
                            Upload notes for Unit {task.unit_number} in Material Library &rarr;
                          </Link>
                        ) : null}
                      </div>

                      <div className="flex items-center gap-2">
                        <button
                          onClick={() => setExpandedTaskId(expanded ? null : task.id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 hover:bg-slate-50"
                        >
                          Why? {expanded ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                        </button>
                        {task.status === "completed" ? (
                          <span className="inline-flex items-center gap-1 rounded-lg bg-teal-100 px-3 py-1.5 text-xs font-semibold text-teal-800">
                            <CheckCircle2 className="h-3.5 w-3.5" /> Completed
                          </span>
                        ) : (
                          <button
                            disabled={completingId === task.id}
                            onClick={() => void handleComplete(task.id)}
                            className="rounded-lg bg-teal-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-50"
                          >
                            {completingId === task.id ? "Saving..." : "Mark Complete"}
                          </button>
                        )}
                      </div>
                    </div>

                    {expanded && (
                      <div className="mt-3 rounded-lg border border-slate-100 bg-slate-50 p-3 text-xs text-slate-700">
                        <p className="font-semibold text-slate-800">Why prioritized now:</p>
                        <ul className="mt-1 list-disc pl-5">
                          {(task.priority_explanation?.reasons ?? ["Balanced syllabus progression"]).map((r, i) => (
                            <li key={i}>{r}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
