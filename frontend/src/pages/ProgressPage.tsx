import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, BarChart3, Loader2, Sparkles } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, ApiError } from "../api/client";
import { CompletionBar, CoverageBadge, MasteryBadge } from "../components/MetricBadges";
import type { ProgressOverview } from "../types/api";

export default function ProgressPage() {
  const [data, setData] = useState<ProgressOverview | null>(null);
  const [showSubtopics, setShowSubtopics] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getProgressOverview()
      .then((res) => setData(res))
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load progress analytics."))
      .finally(() => setLoading(false));
  }, []);

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-xs text-slate-500">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" /> Loading progress analytics...
      </div>
    );
  }

  const mainTopics = (data?.topics ?? []).filter((t) => !t.parent_topic_id || t.node_level === "topic");
  const ledgerTopics = showSubtopics ? data?.topics ?? [] : mainTopics;

  // Prioritize assessed/active main topics so graphs reflect actual learning activity
  const chartSource = [...mainTopics]
    .sort((a, b) => {
      const aAssessed = a.mastery_status !== "not_assessed" ? 1 : 0;
      const bAssessed = b.mastery_status !== "not_assessed" ? 1 : 0;
      if (bAssessed !== aAssessed) return bAssessed - aAssessed;
      if (b.study_completion_pct !== a.study_completion_pct) return b.study_completion_pct - a.study_completion_pct;
      return b.material_coverage_score - a.material_coverage_score;
    })
    .slice(0, 12);

  const topicChartData = chartSource.map((t) => ({
    name: t.topic_title.length > 18 ? `${t.topic_title.slice(0, 18)}…` : t.topic_title,
    coveragePct: Math.round(t.material_coverage_score * 100),
    completionPct: Math.round(t.study_completion_pct),
    masteryPct: typeof t.mastery_score === "number" ? Math.round(t.mastery_score * 100) : null,
  }));

  const attemptChartData = [...(data?.recent_attempts ?? [])]
    .reverse()
    .map((a, idx) => ({
      attempt: a.topic_title ? `#${idx + 1} ${a.topic_title.slice(0, 12)}` : `#${idx + 1}`,
      score: a.score_pct,
    }));

  const recs = data?.revision_recommendations ?? [];
  const masteryPct = data?.overall_mastery_pct;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Progress & Learning Analytics</h1>
        <p className="mt-1 text-sm text-slate-500">
          Tracks Material Coverage (notes available), Study Completion (tasks finished), and Quiz-Verified Mastery strictly separately.
        </p>
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-sky-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-semibold uppercase text-sky-700">Material Coverage</p>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {(data?.overall_material_coverage_pct ?? 0).toFixed(1)}%
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">Notes mapped to syllabus topics</p>
        </div>
        <div className="rounded-xl border border-teal-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-semibold uppercase text-teal-700">Study Task Completion</p>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {(data?.overall_study_completion_pct ?? 0).toFixed(1)}%
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">Scheduled study tasks finished</p>
        </div>
        <div className="rounded-xl border border-amber-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-semibold uppercase text-amber-700">Assessed Mastery</p>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {typeof masteryPct === "number" ? `${masteryPct.toFixed(1)}%` : "Not Assessed"}
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {data?.assessed_topics_count ?? 0} of {mainTopics.length} main topics assessed
          </p>
        </div>
        <div className="rounded-xl border border-rose-200 bg-white p-4 shadow-sm">
          <p className="text-xs font-semibold uppercase text-rose-700">Revision Queue</p>
          <p className="mt-2 text-2xl font-bold text-slate-900">{recs.length}</p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            {data?.weak_topics?.length ?? 0} weak topics • {data?.flashcards_needs_revision_count ?? 0} flashcard flags
          </p>
        </div>
      </div>

      {recs.length > 0 && (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-5">
          <h2 className="flex items-center gap-2 text-sm font-bold text-amber-950">
            <AlertTriangle className="h-4 w-4 text-amber-600" /> Weak Topics & Revision Recommendations
          </h2>
          <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {recs.slice(0, 6).map((rec, i) => (
              <div key={i} className="flex items-start justify-between gap-3 rounded-lg border border-amber-200 bg-white p-3 text-xs">
                <div>
                  <p className="font-bold text-slate-900">
                    Unit {rec.unit_number}: {rec.topic_title}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-600">{rec.reason}</p>
                </div>
                <div className="flex shrink-0 gap-1.5">
                  <Link
                    to="/revision"
                    className="rounded border border-indigo-200 bg-indigo-50 px-2 py-1 text-[11px] font-semibold text-indigo-700 hover:bg-indigo-100"
                  >
                    Revise
                  </Link>
                  <Link
                    to="/quizzes"
                    className="rounded bg-indigo-600 px-2 py-1 text-[11px] font-semibold text-white hover:bg-indigo-700"
                  >
                    Quiz
                  </Link>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-4 flex items-center gap-2 text-sm font-bold text-slate-900">
            <BarChart3 className="h-4 w-4 text-indigo-600" /> Three-Metric Topic Breakdown (%)
          </h2>
          {topicChartData.length === 0 ? (
            <p className="py-12 text-center text-xs text-slate-500">Upload a syllabus to visualize topic metrics.</p>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={topicChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="coveragePct" name="Coverage %" fill="#0284c7" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="completionPct" name="Completion %" fill="#0d9488" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="masteryPct" name="Assessed Mastery %" fill="#d97706" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-4 flex items-center gap-2 text-sm font-bold text-slate-900">
            <Sparkles className="h-4 w-4 text-indigo-600" /> Recent Quiz Score Trajectory
          </h2>
          {attemptChartData.length === 0 ? (
            <div className="flex flex-col items-center justify-center py-12 text-center text-xs text-slate-500">
              <p>No quizzes completed yet — topic mastery remains honestly "Not Assessed" (cold start).</p>
              <Link to="/quizzes" className="mt-2 font-semibold text-indigo-600 hover:underline">
                Take your first grounded quiz →
              </Link>
            </div>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={attemptChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="attempt" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="score" name="Quiz Score %" stroke="#4f46e5" strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Detailed Topic Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-bold text-slate-900">
            Topic-Level Separation Ledger ({ledgerTopics.length})
          </h2>
          <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-slate-600">
            <input
              type="checkbox"
              checked={showSubtopics}
              onChange={(e) => setShowSubtopics(e.target.checked)}
              className="rounded border-slate-300 text-indigo-600"
            />
            Include Subtopics ({data?.topics.length ?? 0} total nodes)
          </label>
        </div>

        {ledgerTopics.length === 0 ? (
          <p className="text-xs text-slate-500">No syllabus topics yet.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2.5">Topic</th>
                  <th className="px-3 py-2.5">Material Coverage</th>
                  <th className="px-3 py-2.5">Study Completion</th>
                  <th className="px-3 py-2.5">Verified Mastery</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {ledgerTopics.map((t) => (
                  <tr key={t.topic_id}>
                    <td className={`px-3 py-2.5 font-medium text-slate-900 ${t.node_level === "subtopic" ? "pl-7 text-slate-600" : ""}`}>
                      Unit {t.unit_number}: {t.topic_title}
                    </td>
                    <td className="px-3 py-2.5">
                      <CoverageBadge status={t.material_coverage_status} score={t.material_coverage_score} />
                    </td>
                    <td className="px-3 py-2.5">
                      <CompletionBar pct={t.study_completion_pct} />
                    </td>
                    <td className="px-3 py-2.5">
                      <div className="flex items-center gap-1.5">
                        <MasteryBadge status={t.mastery_status} score={t.mastery_score} />
                        {t.mastery_status !== "not_assessed" && t.is_cold_start && (
                          <span className="text-[10px] text-slate-400">({t.attempts_count ?? 1} attempt)</span>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
