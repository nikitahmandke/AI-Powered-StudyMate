import React, { useCallback, useEffect, useState } from "react";
import { Activity, Clock, Loader2, RefreshCw } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { AgentRunItem } from "../types/api";

const AGENT_COLORS: Record<string, string> = {
  IntelligentMaterialOrganizationAgent: "bg-sky-100 text-sky-800 border-sky-200",
  SyllabusMappingAgent: "bg-indigo-100 text-indigo-800 border-indigo-200",
  PersonalizedStudyPlannerAgent: "bg-teal-100 text-teal-800 border-teal-200",
  QuizGenerationAgent: "bg-violet-100 text-violet-800 border-violet-200",
  ProgressTrackingAgent: "bg-amber-100 text-amber-800 border-amber-200",
};

export default function AgentsPage() {
  const [runs, setRuns] = useState<AgentRunItem[]>([]);
  const [workflowFilter, setWorkflowFilter] = useState("");
  const [threadFilter, setThreadFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadRuns = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await api.listAgentRuns({
        workflow_type: workflowFilter || undefined,
        thread_id: threadFilter.trim() || undefined,
        limit: 100,
      });
      setRuns(list);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load agent logs.");
    } finally {
      setLoading(false);
    }
  }, [workflowFilter, threadFilter]);

  useEffect(() => {
    void loadRuns();
  }, [loadRuns]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">LangGraph Multi-Agent Activity Logs</h1>
          <p className="mt-1 text-sm text-slate-500">
            Auditable execution traces (`agent_runs`) across all 5 collaborating agents, HITL resumes, and error recoveries.
          </p>
        </div>

        <button
          onClick={() => void loadRuns()}
          className="inline-flex items-center gap-1.5 self-start rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Refresh Traces
        </button>
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}

      <div className="flex flex-wrap gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <select
          value={workflowFilter}
          onChange={(e) => setWorkflowFilter(e.target.value)}
          className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
        >
          <option value="">All Workflows</option>
          <option value="ingestion">ingestion</option>
          <option value="assessment_feedback">assessment_feedback</option>
          <option value="manual_replan">manual_replan</option>
          <option value="syllabus_replan">syllabus_replan</option>
        </select>
        <input
          type="text"
          value={threadFilter}
          onChange={(e) => setThreadFilter(e.target.value)}
          placeholder="Filter by thread_id..."
          className="w-64 rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs"
        />
      </div>

      {loading ? (
        <div className="flex items-center gap-2 py-12 text-xs text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-indigo-600" /> Loading LangGraph traces...
        </div>
      ) : runs.length === 0 ? (
        <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
          <Activity className="mx-auto mb-2 h-8 w-8 text-slate-300" />
          No agent executions recorded yet. Upload material, replan a schedule, or submit a quiz.
        </div>
      ) : (
        <div className="space-y-3">
          {runs.map((run) => (
            <div key={run.id} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${
                      AGENT_COLORS[run.agent_name] ?? "bg-slate-100 text-slate-800 border-slate-200"
                    }`}
                  >
                    {run.agent_name}
                  </span>
                  <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700">
                    {run.workflow_type}
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                      run.status.includes("error") || run.status === "failed"
                        ? "bg-rose-100 text-rose-800"
                        : run.status.includes("hitl")
                        ? "bg-amber-100 text-amber-800"
                        : "bg-emerald-100 text-emerald-800"
                    }`}
                  >
                    {run.status}
                  </span>
                </div>

                <div className="flex items-center gap-3 font-mono text-[11px] text-slate-500">
                  <span>thread: {run.thread_id}</span>
                  <span className="inline-flex items-center gap-1">
                    <Clock className="h-3 w-3" /> {run.latency_ms} ms
                  </span>
                </div>
              </div>

              <pre className="mt-2.5 overflow-x-auto rounded-lg bg-slate-900 p-3 font-mono text-[11px] text-slate-200">
                {JSON.stringify(run.details, null, 2)}
              </pre>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
