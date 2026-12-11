import React, { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertCircle,
  BookOpen,
  CalendarClock,
  CheckCircle2,
  FileText,
  FileUp,
  HelpCircle,
  Layers,
  Loader2,
  MessageSquareText,
  Sparkles,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { CompletionBar, CoverageBadge, MasteryBadge } from "../components/MetricBadges";
import type {
  DocumentItem,
  ProgressOverview,
  RevisionReviewsSummary,
  StudyPlanResponse,
  SubjectItem,
} from "../types/api";

function daysUntil(dateStr?: string | null): number | null {
  if (!dateStr) return null;
  const target = new Date(`${dateStr}T00:00:00`);
  const now = new Date();
  now.setHours(0, 0, 0, 0);
  return Math.ceil((target.getTime() - now.getTime()) / (1000 * 60 * 60 * 24));
}

export default function DashboardPage() {
  const { user } = useAuth();
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [overview, setOverview] = useState<ProgressOverview | null>(null);
  const [plan, setPlan] = useState<StudyPlanResponse | null>(null);
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [revisionSummary, setRevisionSummary] = useState<RevisionReviewsSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function loadDashboard() {
      setLoading(true);
      setError(null);
      try {
        const [subjRes, ovRes, planRes, docRes, revRes] = await Promise.allSettled([
          api.listSubjects(),
          api.getProgressOverview(),
          api.getActivePlan(),
          api.listDocuments(),
          api.getRevisionSummary(),
        ]);
        if (!active) return;
        if (subjRes.status === "fulfilled") setSubjects(subjRes.value);
        if (ovRes.status === "fulfilled") setOverview(ovRes.value);
        if (planRes.status === "fulfilled") setPlan(planRes.value);
        if (docRes.status === "fulfilled") setDocs(docRes.value);
        if (revRes.status === "fulfilled") setRevisionSummary(revRes.value);
      } catch (err) {
        if (active) setError(err instanceof ApiError ? err.message : "Could not load dashboard data.");
      } finally {
        if (active) setLoading(false);
      }
    }
    void loadDashboard();
    return () => {
      active = false;
    };
  }, []);

  const mainTopics = useMemo(
    () => (overview?.topics ?? []).filter((t) => !t.parent_topic_id || t.node_level === "topic"),
    [overview]
  );

  const missingTopics = useMemo(
    () => mainTopics.filter((t) => t.material_coverage_status === "missing"),
    [mainTopics]
  );

  const todaysTasks = useMemo(() => {
    const tasks = plan?.tasks ?? [];
    const todayStr = new Date().toISOString().slice(0, 10);
    const pending = tasks.filter((t) => t.status !== "completed");
    const todayPending = pending.filter((t) => t.scheduled_date <= todayStr);
    return (todayPending.length > 0 ? todayPending : pending).slice(0, 5);
  }, [plan]);

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-xs text-slate-500">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" /> Loading your study workspace...
      </div>
    );
  }

  const weakTopics = overview?.weak_topics ?? [];
  const recList = overview?.revision_recommendations ?? [];
  const recentQuizzes = overview?.recent_attempts ?? [];
  const masteryPct = overview?.overall_mastery_pct;

  return (
    <div className="space-y-6">
      {/* Header & Quick Student Actions */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">
            Welcome back{user?.full_name ? `, ${user.full_name.split(" ")[0]}` : ""}
          </h1>
          <p className="mt-1 text-sm text-slate-500">
            Your organized syllabus progress, upcoming study sessions, and revision priorities at a glance.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <Link
            to="/materials"
            className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-indigo-700"
          >
            <FileUp className="h-3.5 w-3.5" /> Upload Notes
          </Link>
          <Link
            to="/revision"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <Layers className="h-3.5 w-3.5 text-indigo-600" /> Smart Revision
          </Link>
          <Link
            to="/quizzes"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <HelpCircle className="h-3.5 w-3.5 text-indigo-600" /> Practice Quiz
          </Link>
          <Link
            to="/chat"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
          >
            <MessageSquareText className="h-3.5 w-3.5 text-indigo-600" /> Ask Study Assistant
          </Link>
        </div>
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}

      {/* Three Strictly Separated Learning Indicators */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        <div className="rounded-xl border border-sky-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-sky-700">Syllabus Coverage</span>
            <BookOpen className="h-4 w-4 text-sky-500" />
          </div>
          <p className="mt-2 text-3xl font-bold text-slate-900">
            {(overview?.overall_material_coverage_pct ?? 0).toFixed(1)}%
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Topics supported by your {docs.length} uploaded document(s)
          </p>
        </div>

        <div className="rounded-xl border border-teal-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-teal-700">Study Completion</span>
            <CheckCircle2 className="h-4 w-4 text-teal-500" />
          </div>
          <p className="mt-2 text-3xl font-bold text-slate-900">
            {(overview?.overall_study_completion_pct ?? 0).toFixed(1)}%
          </p>
          <div className="mt-2">
            <CompletionBar pct={overview?.overall_study_completion_pct ?? 0} />
          </div>
        </div>

        <div className="rounded-xl border border-amber-200 bg-white p-5 shadow-sm">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-amber-700">Assessment Mastery</span>
            <Sparkles className="h-4 w-4 text-amber-500" />
          </div>
          <p className="mt-2 text-3xl font-bold text-slate-900">
            {typeof masteryPct === "number" ? `${masteryPct.toFixed(1)}%` : "Not Assessed"}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {overview?.assessed_topics_count ?? 0} of {mainTopics.length} main topics verified via quizzes
          </p>
        </div>
      </div>

      {/* Subjects & Exam Countdowns + Today's Tasks */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-900">Subjects & Upcoming Exams</h2>
            <Link to="/syllabus" className="text-xs font-semibold text-indigo-600 hover:underline">
              Manage Syllabi →
            </Link>
          </div>
          {subjects.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">
              No subjects added yet. Create your first subject in Syllabus Mapping.
            </p>
          ) : (
            <div className="space-y-2.5">
              {subjects.map((s) => {
                const daysLeft = daysUntil(s.exam_date);
                return (
                  <div key={s.id} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50/70 px-3.5 py-3">
                    <div>
                      <p className="text-xs font-bold text-slate-900">
                        {s.name} <span className="font-mono text-[11px] font-normal text-slate-500">({s.code})</span>
                      </p>
                      <p className="mt-0.5 text-[11px] text-slate-500">
                        {s.topic_count} syllabus nodes • {(s.material_coverage_pct ?? 0).toFixed(1)}% covered
                      </p>
                    </div>
                    <div className="text-right">
                      {daysLeft !== null ? (
                        <span
                          className={`inline-block rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                            daysLeft <= 7 ? "bg-rose-100 text-rose-800" : "bg-indigo-100 text-indigo-800"
                          }`}
                        >
                          {daysLeft >= 0 ? `${daysLeft}d to exam` : "Exam passed"}
                        </span>
                      ) : (
                        <span className="text-[11px] text-slate-400">No exam date set</span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-sm font-bold text-slate-900">
              <CalendarClock className="h-4 w-4 text-indigo-600" /> Today&apos;s Study Tasks
            </h2>
            <Link to="/planner" className="text-xs font-semibold text-indigo-600 hover:underline">
              Full Schedule →
            </Link>
          </div>
          {todaysTasks.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">
              No pending study tasks. Open Study Planner to generate your schedule.
            </p>
          ) : (
            <div className="space-y-2">
              {todaysTasks.map((t) => (
                <div key={t.id} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50/70 px-3.5 py-2.5 text-xs">
                  <div className="min-w-0 pr-3">
                    <p className="truncate font-semibold text-slate-900">
                      Unit {t.unit_number}: {t.topic_title}
                    </p>
                    <p className="mt-0.5 text-[11px] text-slate-500">
                      {t.scheduled_date} • {t.duration_mins} min •{" "}
                      <span className="capitalize font-medium text-indigo-700">{t.task_type}</span>
                      {t.material_coverage_status === "missing" && (
                        <span className="ml-1.5 text-amber-700">(Notes missing)</span>
                      )}
                    </p>
                  </div>
                  <span className="shrink-0 rounded bg-slate-200 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
                    {t.status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Weak Topics / Revision + Missing Study Materials */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-900">Weak Topics & Upcoming Revisions</h2>
            <Link to="/progress" className="text-xs font-semibold text-indigo-600 hover:underline">
              Analytics →
            </Link>
          </div>
          {weakTopics.length === 0 && recList.length === 0 && (revisionSummary?.upcoming?.length ?? 0) === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">
              No weak topics or flagged flashcards yet. Take a quiz or review cards in Smart Revision to surface personalized focus areas.
            </p>
          ) : (
            <div className="space-y-2.5 text-xs">
              {weakTopics.slice(0, 3).map((w) => (
                <div key={w.topic_id} className="flex items-center justify-between rounded-lg border border-rose-200 bg-rose-50/60 px-3 py-2.5">
                  <div>
                    <p className="font-semibold text-slate-900">
                      Unit {w.unit_number}: {w.topic_title}
                    </p>
                    <p className="text-[11px] text-rose-700">Assessed quiz mastery needs reinforcement</p>
                  </div>
                  <MasteryBadge status={w.mastery_status} score={w.mastery_score} />
                </div>
              ))}
              {recList.slice(0, 3).map((r, i) => (
                <div key={i} className="flex items-center justify-between rounded-lg border border-amber-200 bg-amber-50/60 px-3 py-2.5">
                  <div>
                    <p className="font-semibold text-slate-900">
                      Unit {r.unit_number}: {r.topic_title}
                    </p>
                    <p className="text-[11px] text-amber-800">{r.reason}</p>
                  </div>
                  <Link to="/revision" className="shrink-0 rounded bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-700">
                    Revise
                  </Link>
                </div>
              ))}
              {(revisionSummary?.upcoming ?? []).slice(0, 2).map((u, idx) => (
                <div key={idx} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-[11px]">
                  <span className="truncate font-medium text-slate-800">{u.front}</span>
                  <span className="ml-2 shrink-0 text-slate-500">Interval: {u.interval_days}d</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-sm font-bold text-slate-900">
              <AlertCircle className="h-4 w-4 text-amber-500" /> Missing Study Materials ({missingTopics.length})
            </h2>
            <Link to="/materials" className="text-xs font-semibold text-indigo-600 hover:underline">
              Upload Notes →
            </Link>
          </div>
          {missingTopics.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">
              All main syllabus topics currently have supporting study materials mapped.
            </p>
          ) : (
            <div className="space-y-2">
              {missingTopics.slice(0, 5).map((t) => (
                <div key={t.topic_id} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-3 py-2 text-xs">
                  <span className="truncate font-medium text-slate-800">
                    Unit {t.unit_number}: {t.topic_title}
                  </span>
                  <CoverageBadge status={t.material_coverage_status} score={t.material_coverage_score} />
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Recent Quizzes + Recent Uploads */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-bold text-slate-900">Recent Quiz Performance</h2>
            <Link to="/quizzes" className="text-xs font-semibold text-indigo-600 hover:underline">
              Take Quiz →
            </Link>
          </div>
          {recentQuizzes.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">No quiz attempts submitted yet.</p>
          ) : (
            <div className="space-y-2">
              {recentQuizzes.slice(0, 5).map((q) => (
                <div key={q.attempt_id} className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2.5 text-xs">
                  <div>
                    <p className="font-semibold text-slate-900">{q.topic_title ?? "Topic Quiz"}</p>
                    <p className="text-[11px] text-slate-500 capitalize">
                      {q.quiz_type ?? "mcq"} • {q.difficulty ?? "medium"} • {new Date(q.submitted_at).toLocaleDateString()}
                    </p>
                  </div>
                  <span
                    className={`rounded-full px-2.5 py-0.5 font-mono text-xs font-bold ${
                      q.score_pct >= 75
                        ? "bg-emerald-100 text-emerald-800"
                        : q.score_pct >= 55
                        ? "bg-amber-100 text-amber-800"
                        : "bg-rose-100 text-rose-800"
                    }`}
                  >
                    {q.score_pct.toFixed(0)}%
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="flex items-center gap-1.5 text-sm font-bold text-slate-900">
              <FileText className="h-4 w-4 text-indigo-600" /> Recently Uploaded Documents
            </h2>
            <Link to="/materials" className="text-xs font-semibold text-indigo-600 hover:underline">
              Library →
            </Link>
          </div>
          {docs.length === 0 ? (
            <p className="py-6 text-center text-xs text-slate-500">No documents uploaded yet.</p>
          ) : (
            <div className="space-y-2">
              {docs.slice(0, 5).map((d) => (
                <div key={d.id} className="flex items-center justify-between rounded-lg border border-slate-100 px-3 py-2.5 text-xs">
                  <div className="min-w-0 pr-3">
                    <p className="truncate font-semibold text-slate-900">{d.original_filename}</p>
                    <p className="text-[11px] text-slate-500">
                      {d.doc_format.toUpperCase()} • {d.chunk_count} indexed chunks • {d.material_type}
                    </p>
                  </div>
                  <span className="shrink-0 rounded bg-slate-100 px-2 py-0.5 text-[10px] font-semibold uppercase text-slate-700">
                    {d.status}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
