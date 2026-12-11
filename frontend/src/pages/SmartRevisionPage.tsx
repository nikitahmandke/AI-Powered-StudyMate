import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Copy,
  Download,
  FileSpreadsheet,
  GitBranch,
  KeyRound,
  Layers,
  Loader2,
  RefreshCw,
  RotateCw,
  Sparkles,
} from "lucide-react";
import { api, ApiError, subscribeJobEvents } from "../api/client";
import MaterialSourceSelector from "../components/MaterialSourceSelector";
import MermaidDiagram from "../components/MermaidDiagram";
import type {
  DocumentItem,
  JobSSEEventPayload,
  RevisionArtifact,
  RevisionMode,
  SubjectItem,
  SyllabusCoverageResponse,
} from "../types/api";

type RevisionScope = "topic" | "unit" | "subject";

const MODES: { id: RevisionMode; label: string; desc: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "keywords", label: "Key Concepts", desc: "Terminology, acronyms & essential points", icon: KeyRound },
  { id: "summary", label: "Concept Summary", desc: "Definition, components, working & examples", icon: BookOpen },
  { id: "visual", label: "Visual Revision", desc: "Flowcharts, concept maps & comparisons", icon: GitBranch },
  { id: "flashcards", label: "Flashcards", desc: "Active recall with SM-2 spaced repetition", icon: Layers },
  { id: "cheatsheet", label: "Quick Sheet", desc: "Compact exam-prep revision sheet", icon: FileSpreadsheet },
];

function formatArtifactAsMarkdown(artifact: RevisionArtifact, mode: RevisionMode): string {
  const lines: string[] = [`# ${artifact.concept_title}`, `*Mode: ${mode.toUpperCase()}*`, ""];
  const content = artifact.content || {};

  const renderSingleBlock = (title: string, body: Record<string, any>, revQs?: any[]) => {
    lines.push(`### ${title}`);
    if (body.definition) lines.push(`**Definition:** ${body.definition}`);
    if (body.core_idea) lines.push(`**Core Idea:** ${body.core_idea}`);
    if (body.one_line_summary) lines.push(`**Exam Takeaway:** ${body.one_line_summary}`);
    for (const comp of body.components ?? []) {
      lines.push(`- **${comp.name}:** ${comp.detail}`);
    }
    for (const w of body.working_explanation ?? []) {
      lines.push(`- ${w.point} *(${w.citation})*`);
    }
    for (const t of body.terms ?? body.must_know_terms ?? []) {
      lines.push(`- **${t.term}:** ${t.definition}`);
    }
    for (const f of body.formulas ?? []) {
      lines.push(`- \`${f.expression}\` *(${f.citation})*`);
    }
    for (const ep of body.essential_points ?? []) {
      lines.push(`- ${ep.point} *(${ep.citation})*`);
    }
    for (const chk of body.exam_checklist ?? []) {
      lines.push(`- [ ] ${chk}`);
    }
    for (const c of body.cards ?? []) {
      lines.push(`- **Q:** ${c.front}\n  **A:** ${c.back}`);
    }
    if (body.mermaid_code) {
      lines.push("```mermaid", String(body.mermaid_code), "```");
    }
    if (revQs && revQs.length > 0) {
      lines.push("", "**Important Revision Questions:**");
      for (const rq of revQs) {
        lines.push(`- **Q:** ${rq.question}\n  *Ans:* ${rq.answer} *(${rq.citation})*`);
      }
    }
    lines.push("");
  };

  if (Array.isArray(content.units)) {
    for (const u of content.units) {
      lines.push(`## Unit ${u.unit_number}: ${u.unit_title}`, "");
      for (const tp of u.topics ?? []) {
        if (tp.insufficient_evidence) {
          lines.push(`### ${tp.topic_title}`, `> Insufficient uploaded study materials.`, "");
        } else {
          renderSingleBlock(tp.topic_title, tp.data || {}, tp.revision_questions);
        }
      }
    }
  } else {
    renderSingleBlock(artifact.concept_title, content, content.revision_questions);
  }

  if (artifact.citations?.length) {
    lines.push("## Supporting Citations", ...artifact.citations.map((c) => `- ${c}`));
  }
  return lines.join("\n");
}

function TopicModeBody({
  mode,
  data,
  title,
  revisionQuestions,
}: {
  mode: RevisionMode;
  data: Record<string, any>;
  title: string;
  revisionQuestions?: { question: string; answer: string; citation: string }[];
}) {
  return (
    <div className="space-y-4">
      {mode === "keywords" && (
        <div className="space-y-4">
          {(data.terms ?? []).length > 0 && (
            <div>
              <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-500">
                Important Terminology &amp; Full Forms
              </h3>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {data.terms.map((t: any, i: number) => (
                  <div key={i} className="rounded-lg border border-slate-200 bg-slate-50/70 p-3.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-bold text-slate-900">{t.term}</span>
                      <span className="rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-indigo-700">
                        {t.category}
                      </span>
                    </div>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-700">{t.definition}</p>
                    <p className="mt-1 text-[10px] text-slate-400">Source: {t.citation}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(data.formulas ?? []).length > 0 && (
            <div>
              <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-500">Formulas &amp; Expressions</h3>
              <ul className="space-y-1.5">
                {data.formulas.map((f: any, i: number) => (
                  <li key={i} className="rounded-lg border border-indigo-200 bg-indigo-50/60 px-3 py-2 font-mono text-xs text-indigo-950">
                    {f.expression} <span className="ml-2 font-sans text-[10px] text-slate-500">({f.citation})</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {(data.essential_points ?? []).length > 0 && (
            <div>
              <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-500">Essential Revision Points</h3>
              <ul className="space-y-1.5 text-xs text-slate-700">
                {data.essential_points.map((ep: any, i: number) => (
                  <li key={i} className="flex items-start gap-2">
                    <Sparkles className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-500" />
                    <span>
                      {ep.point} <span className="text-[10px] text-slate-400">({ep.citation})</span>
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {mode === "summary" && (
        <div className="space-y-4 text-xs leading-relaxed text-slate-700">
          {data.definition && (
            <div className="rounded-lg border-l-4 border-indigo-600 bg-indigo-50/60 p-4">
              <p className="text-[11px] font-bold uppercase tracking-wider text-indigo-700">Definition</p>
              <p className="mt-1 text-sm font-medium text-slate-900">{data.definition}</p>
            </div>
          )}

          {data.core_idea && (
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
              <p className="text-[11px] font-bold uppercase tracking-wider text-slate-600">Core Idea</p>
              <p className="mt-1 text-slate-800">{data.core_idea}</p>
            </div>
          )}

          {(data.components ?? []).length > 0 && (
            <div>
              <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-600">Important Components</p>
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                {data.components.map((comp: any, i: number) => (
                  <div key={i} className="rounded-lg border border-slate-200 p-3">
                    <p className="font-bold text-slate-900">{comp.name}</p>
                    <p className="mt-1 text-slate-600">{comp.detail}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(data.working_explanation ?? []).length > 0 && (
            <div>
              <p className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-600">Working &amp; Explanation</p>
              <ul className="list-disc space-y-1.5 pl-5">
                {data.working_explanation.map((w: any, i: number) => (
                  <li key={i}>
                    {w.point} <span className="text-[10px] text-slate-400">({w.citation})</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {(data.applications_examples ?? []).length > 0 && (
            <div>
              <p className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-600">Supported Examples &amp; Tools</p>
              <ul className="list-disc space-y-1 pl-5 text-slate-700">
                {data.applications_examples.map((ex: any, i: number) => (
                  <li key={i}>{ex.example}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {mode === "visual" && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3.5 py-2.5 text-xs">
            <div>
              <span className="rounded bg-indigo-100 px-2 py-0.5 font-semibold uppercase text-indigo-800">
                {String(data.diagram_type ?? "concept_map").replace("_", " ")}
              </span>
              <span className="ml-2 text-slate-600">{data.rationale}</span>
            </div>
          </div>

          {data.table && (
            <div className="overflow-x-auto rounded-lg border border-slate-200">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-[11px] uppercase text-slate-600">
                  <tr>
                    {data.table.columns.map((col: string) => (
                      <th key={col} className="px-3.5 py-2.5 font-semibold">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {data.table.rows.map((row: string[], rIdx: number) => (
                    <tr key={rIdx}>
                      {row.map((cell, cIdx) => (
                        <td key={cIdx} className={`px-3.5 py-2.5 ${cIdx === 0 ? "font-semibold text-slate-900" : "text-slate-700"}`}>
                          {cell}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {data.mermaid_code && <MermaidDiagram code={data.mermaid_code} title={title} />}
        </div>
      )}

      {mode === "cheatsheet" && (
        <div className="space-y-4 text-xs text-slate-700">
          {data.one_line_summary && (
            <div className="rounded-lg bg-slate-900 p-4 text-white">
              <p className="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">Core Exam Takeaway</p>
              <p className="mt-1 text-sm font-medium">{data.one_line_summary}</p>
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-lg border border-slate-200 p-4">
              <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-500">Must-Know Terms</p>
              <ul className="space-y-1.5">
                {(data.must_know_terms ?? []).map((t: any, i: number) => (
                  <li key={i}>
                    <span className="font-bold text-slate-900">{t.term}:</span> {t.definition}
                  </li>
                ))}
              </ul>
            </div>

            <div className="rounded-lg border border-slate-200 p-4">
              <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-500">Exam Checklist</p>
              <ul className="list-disc space-y-1.5 pl-4">
                {(data.exam_checklist ?? []).map((pt: string, i: number) => (
                  <li key={i}>{pt}</li>
                ))}
              </ul>
              {(data.key_distinctions ?? []).length > 0 && (
                <>
                  <p className="mb-1.5 mt-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">Key Distinctions</p>
                  <ul className="list-disc space-y-1 pl-4 text-indigo-900">
                    {data.key_distinctions.map((d: string, i: number) => (
                      <li key={i}>{d}</li>
                    ))}
                  </ul>
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {revisionQuestions && revisionQuestions.length > 0 && (
        <div className="rounded-lg border border-indigo-100 bg-indigo-50/40 p-3.5 text-xs">
          <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-indigo-800">
            Important Revision Questions
          </p>
          <div className="space-y-2">
            {revisionQuestions.map((rq, idx) => (
              <details key={idx} className="rounded-md border border-indigo-100 bg-white px-3 py-2">
                <summary className="cursor-pointer font-semibold text-slate-900">{rq.question}</summary>
                <p className="mt-1.5 leading-relaxed text-slate-700">{rq.answer}</p>
                <p className="mt-1 text-[10px] text-slate-400">Source: {rq.citation}</p>
              </details>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default function SmartRevisionPage() {
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [subjectId, setSubjectId] = useState("");
  const [coverage, setCoverage] = useState<SyllabusCoverageResponse | null>(null);
  const [scope, setScope] = useState<RevisionScope>("topic");
  const [selectedUnit, setSelectedUnit] = useState<number | "">("");
  const [selectedMainTopicId, setSelectedMainTopicId] = useState("");
  const [selectedSubtopicId, setSelectedSubtopicId] = useState("");
  const [mode, setMode] = useState<RevisionMode>("summary");

  const [artifact, setArtifact] = useState<RevisionArtifact | null>(null);
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [liveJob, setLiveJob] = useState<JobSSEEventPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [expandedUnits, setExpandedUnits] = useState<Record<number, boolean>>({});
  const [expandedTopics, setExpandedTopics] = useState<Record<string, boolean>>({});

  // Flashcard interactive state
  const [cardIdx, setCardIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const unsubRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    Promise.all([api.listSubjects(), api.listDocuments().catch(() => [] as DocumentItem[])])
      .then(([list, docs]) => {
        setSubjects(list);
        setDocuments(docs);
        if (list.length > 0) setSubjectId(list[0].id);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
    return () => unsubRef.current?.();
  }, []);

  useEffect(() => {
    setSelectedDocIds([]);
    if (!subjectId) {
      setCoverage(null);
      return;
    }
    api
      .getSubjectCoverage(subjectId)
      .then((cov) => {
        setCoverage(cov);
        const firstUnit = cov.units?.[0]?.unit_number ?? cov.topics?.[0]?.unit_number ?? "";
        setSelectedUnit(firstUnit);
      })
      .catch(() => setCoverage(null));
  }, [subjectId]);

  const unitOptions = useMemo(() => {
    if (coverage?.units?.length) {
      return coverage.units.map((u) => ({ unit_number: u.unit_number, unit_title: u.unit_title }));
    }
    const seen = new Map<number, string>();
    (coverage?.topics ?? []).forEach((t) => {
      if (!seen.has(t.unit_number)) seen.set(t.unit_number, t.unit_title);
    });
    return Array.from(seen.entries()).map(([unit_number, unit_title]) => ({ unit_number, unit_title }));
  }, [coverage]);

  const mainTopics = useMemo(() => {
    const all = coverage?.topics ?? [];
    return all.filter(
      (t) =>
        (selectedUnit === "" || t.unit_number === selectedUnit) &&
        (t.node_level === "topic" || (!t.parent_topic_id && t.node_level !== "subtopic"))
    );
  }, [coverage, selectedUnit]);

  const subtopics = useMemo(() => {
    if (!selectedMainTopicId) return [];
    return (coverage?.topics ?? []).filter((t) => t.parent_topic_id === selectedMainTopicId);
  }, [coverage, selectedMainTopicId]);

  useEffect(() => {
    if (mainTopics.length > 0) {
      if (!mainTopics.some((t) => t.topic_id === selectedMainTopicId)) {
        setSelectedMainTopicId(mainTopics[0].topic_id);
        setSelectedSubtopicId("");
      }
    } else {
      setSelectedMainTopicId("");
      setSelectedSubtopicId("");
    }
  }, [mainTopics, selectedMainTopicId]);

  const effectiveTopicId = scope === "topic" ? selectedSubtopicId || selectedMainTopicId || undefined : undefined;

  const initAccordionState = useCallback((res: RevisionArtifact) => {
    const units: any[] = res.content?.units ?? [];
    if (!units.length) return;
    const uMap: Record<number, boolean> = {};
    const tMap: Record<string, boolean> = {};
    units.forEach((u, ui) => {
      uMap[u.unit_number] = ui === 0;
      (u.topics ?? []).forEach((t: any, ti: number) => {
        const key = `${u.unit_number}_${t.topic_id || t.topic_title}`;
        tMap[key] = ui === 0 && ti < 2 && !t.insufficient_evidence;
      });
    });
    setExpandedUnits(uMap);
    setExpandedTopics(tMap);
  }, []);

  const fetchOrGenerate = useCallback(
    async (forceRefresh: boolean = false) => {
      if (!subjectId && !effectiveTopicId) return;
      if (scope === "topic" && mainTopics.length > 0 && !effectiveTopicId) return;
      unsubRef.current?.();
      setGenerating(true);
      setLiveJob(null);
      setError(null);
      setStatusMsg(null);
      setCardIdx(0);
      setFlipped(false);

      const payload = {
        subject_id: subjectId || undefined,
        topic_id: scope === "topic" ? effectiveTopicId : undefined,
        unit_number: scope === "subject" || selectedUnit === "" ? undefined : selectedUnit,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        scope,
        mode,
        force_refresh: forceRefresh,
      };

      try {
        if (scope === "unit" || scope === "subject") {
          const job = await api.generateRevisionAsync(payload);
          setLiveJob({
            job_id: job.id,
            job_type: job.job_type,
            status: job.status as JobSSEEventPayload["status"],
            progress_pct: job.progress_pct,
            current_step: job.current_step,
            thread_id: job.thread_id,
          });
          unsubRef.current = subscribeJobEvents(
            job.id,
            (ev) => {
              setLiveJob(ev);
              if (ev.status === "completed") {
                const artId = ev.result?.artifact_id as string | undefined;
                if (artId) {
                  void api
                    .getRevisionArtifact(artId)
                    .then((art) => {
                      setArtifact(art);
                      initAccordionState(art);
                    })
                    .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load generated revision."))
                    .finally(() => {
                      setGenerating(false);
                      setLiveJob(null);
                    });
                } else {
                  setGenerating(false);
                }
              } else if (ev.status === "failed") {
                setGenerating(false);
                setError(ev.error_message || "Unit/Subject revision generation failed.");
              }
            },
            (errMsg) => {
              setGenerating(false);
              setError(errMsg);
            }
          );
        } else {
          const res = await api.generateRevision(payload);
          setArtifact(res);
          initAccordionState(res);
          setGenerating(false);
        }
      } catch (err) {
        setGenerating(false);
        setError(err instanceof ApiError ? err.message : "Failed to generate revision workspace resource.");
      }
    },
    [subjectId, scope, effectiveTopicId, selectedUnit, selectedDocIds, mainTopics.length, mode, initAccordionState]
  );

  useEffect(() => {
    if (!subjectId) return;
    if (scope === "topic") {
      if (mainTopics.length > 0 && !effectiveTopicId) return;
      if (!effectiveTopicId && selectedUnit === "") return;
    }
    if (scope === "unit" && selectedUnit === "" && unitOptions.length > 0) return;
    void fetchOrGenerate(false);
  }, [subjectId, scope, effectiveTopicId, selectedUnit, unitOptions.length, mainTopics.length, mode, fetchOrGenerate]);

  const handleFlashcardReview = async (label: "known" | "needs_revision") => {
    const cards: any[] = artifact?.content?.cards ?? [];
    const current = cards[cardIdx];
    if (!current) return;
    setReviewing(true);
    setStatusMsg(null);
    try {
      const res = await api.reviewFlashcard({
        artifact_id: artifact?.id,
        topic_id: current.topic_id || effectiveTopicId,
        card_key: current.card_key,
        front: current.front,
        back: current.back,
        confidence_label: label,
      });
      setStatusMsg(res.note);
      setArtifact((prev) => {
        if (!prev?.content?.cards) return prev;
        const updated = prev.content.cards.map((c: any, idx: number) =>
          idx === cardIdx
            ? { ...c, confidence_label: label, interval_days: res.interval_days, next_review_at: res.next_review_at }
            : c
        );
        return { ...prev, content: { ...prev.content, cards: updated } };
      });
      if (cardIdx < cards.length - 1) {
        setCardIdx((i) => i + 1);
        setFlipped(false);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not record flashcard review.");
    } finally {
      setReviewing(false);
    }
  };

  const handleCopyMarkdown = async () => {
    if (!artifact) return;
    try {
      await navigator.clipboard.writeText(formatArtifactAsMarkdown(artifact, mode));
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard permissions
    }
  };

  const handleDownloadMarkdown = () => {
    if (!artifact) return;
    const md = formatArtifactAsMarkdown(artifact, mode);
    const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const safeName = artifact.concept_title.replace(/[^A-Za-z0-9_-]+/g, "_").slice(0, 60);
    a.href = url;
    a.download = `${safeName}_${mode}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-xs text-slate-500">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" /> Loading Smart Revision workspace...
      </div>
    );
  }

  const cards: any[] = artifact?.content?.cards ?? [];
  const activeCard = cards[cardIdx];
  const hierarchicalUnits: any[] = artifact?.content?.units ?? [];
  const isHierarchical = hierarchicalUnits.length > 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Smart Revision</h1>
          <p className="mt-1 text-sm text-slate-500">
            Topic, entire-unit, or full-subject revision grounded in your uploaded materials with SM-2 spaced repetition.
          </p>
        </div>

        <button
          onClick={() => void fetchOrGenerate(true)}
          disabled={generating || !subjectId}
          className="inline-flex items-center gap-1.5 self-start rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
        >
          {generating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <RefreshCw className="h-3.5 w-3.5" />}
          Regenerate Resource
        </button>
      </div>

      {/* Scope Toggle: Individual Topic / Entire Unit / Entire Subject */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-slate-700">Revision Scope:</span>
          {(
            [
              { id: "topic", label: "Individual Topic" },
              { id: "unit", label: "Entire Unit" },
              { id: "subject", label: "Entire Subject" },
            ] as const
          ).map((sc) => (
            <button
              key={sc.id}
              type="button"
              onClick={() => setScope(sc.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                scope === sc.id
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "bg-slate-100 text-slate-700 hover:bg-slate-200"
              }`}
            >
              {sc.label}
            </button>
          ))}
        </div>
        <span className="text-[11px] text-slate-400">
          {scope === "topic"
            ? "Focused deep-dive for one main topic or subtopic"
            : scope === "unit"
            ? "Covers all topics across the selected unit without duplicate cards"
            : "Unit-by-unit subject pack with missing-topic detection"}
        </span>
      </div>

      {/* Hierarchy Selector: Subject -> Unit -> Main Topic -> Subtopic */}
      <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:grid-cols-2 lg:grid-cols-4">
        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Subject</label>
          <select
            value={subjectId}
            onChange={(e) => setSubjectId(e.target.value)}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
          >
            {subjects.length === 0 ? (
              <option value="">No subjects yet</option>
            ) : (
              subjects.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name}
                </option>
              ))
            )}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Unit</label>
          <select
            value={scope === "subject" ? "" : selectedUnit}
            disabled={scope === "subject"}
            onChange={(e) => setSelectedUnit(e.target.value ? Number(e.target.value) : "")}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs disabled:bg-slate-50"
          >
            <option value="">{scope === "subject" ? "All Units in Subject" : "All Units"}</option>
            {unitOptions.map((u) => (
              <option key={u.unit_number} value={u.unit_number}>
                Unit {u.unit_number}: {u.unit_title}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Main Topic</label>
          <select
            value={scope === "topic" ? selectedMainTopicId : ""}
            disabled={scope !== "topic"}
            onChange={(e) => {
              setSelectedMainTopicId(e.target.value);
              setSelectedSubtopicId("");
            }}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs disabled:bg-slate-50"
          >
            {scope !== "topic" ? (
              <option value="">{scope === "unit" ? "All Topics in Selected Unit" : "All Topics in Subject"}</option>
            ) : mainTopics.length === 0 ? (
              <option value="">No topics in unit</option>
            ) : (
              mainTopics.map((t) => (
                <option key={t.topic_id} value={t.topic_id}>
                  {t.topic_title} ({t.material_coverage_status})
                </option>
              ))
            )}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-slate-600">Subtopic (Optional)</label>
          <select
            value={scope === "topic" ? selectedSubtopicId : ""}
            onChange={(e) => setSelectedSubtopicId(e.target.value)}
            disabled={scope !== "topic" || subtopics.length === 0}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs disabled:bg-slate-50"
          >
            <option value="">{scope === "topic" ? "Entire Main Topic" : "Included per topic"}</option>
            {subtopics.map((st) => (
              <option key={st.topic_id} value={st.topic_id}>
                {st.topic_title}
              </option>
            ))}
          </select>
        </div>

        <div className="sm:col-span-2 lg:col-span-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5">
          <MaterialSourceSelector
            documents={documents}
            subjectId={subjectId || undefined}
            selectedDocIds={selectedDocIds}
            onChange={setSelectedDocIds}
            compactLabel="Material Source"
          />
          <span className="text-[11px] text-slate-400">
            Focus Smart Revision on specific YouTube lectures, handwritten notes, or uploaded documents.
          </span>
        </div>
      </div>

      {/* Mode Tabs */}
      <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-5">
        {MODES.map((m) => {
          const Icon = m.icon;
          const active = mode === m.id;
          return (
            <button
              key={m.id}
              onClick={() => setMode(m.id)}
              className={`flex flex-col items-start rounded-xl border p-3 text-left transition-all ${
                active
                  ? "border-indigo-600 bg-indigo-50/70 shadow-sm ring-1 ring-indigo-600"
                  : "border-slate-200 bg-white hover:border-indigo-300"
              }`}
            >
              <div className="flex items-center gap-2">
                <Icon className={`h-4 w-4 ${active ? "text-indigo-600" : "text-slate-500"}`} />
                <span className={`text-xs font-bold ${active ? "text-indigo-900" : "text-slate-800"}`}>{m.label}</span>
              </div>
              <span className="mt-1 text-[11px] leading-snug text-slate-500">{m.desc}</span>
            </button>
          );
        })}
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}
      {statusMsg && (
        <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs text-emerald-900">{statusMsg}</div>
      )}

      {generating ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white px-6 py-14 text-xs text-slate-600">
          <Loader2 className="mb-2.5 h-6 w-6 animate-spin text-indigo-600" />
          <p className="font-semibold text-slate-800">
            Building grounded {MODES.find((m) => m.id === mode)?.label} ({scope} scope)...
          </p>
          {liveJob && (
            <div className="mt-4 w-full max-w-md space-y-1.5">
              <div className="flex justify-between text-[11px] font-medium text-indigo-800">
                <span>{liveJob.current_step.replace(/_/g, " ")}</span>
                <span className="font-mono">{liveJob.progress_pct.toFixed(0)}%</span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-indigo-100">
                <div className="h-full bg-indigo-600 transition-all" style={{ width: `${liveJob.progress_pct}%` }} />
              </div>
            </div>
          )}
        </div>
      ) : !artifact ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-xs text-slate-500">
          Select a subject and scope above to open Smart Revision.
        </div>
      ) : artifact.insufficient_evidence ? (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-6 text-amber-900">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
            <div>
              <h2 className="text-sm font-bold">Study Material Missing for "{artifact.concept_title}"</h2>
              <p className="mt-1 text-xs leading-relaxed">
                {artifact.message ??
                  "No grounded study material chunks match this selection yet. Upload relevant notes in the Material Library before generating revision resources."}
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
                {MODES.find((m) => m.id === mode)?.label} • {scope.toUpperCase()} SCOPE
              </span>
              <h2 className="text-lg font-bold text-slate-900">{artifact.concept_title}</h2>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-medium text-emerald-700">
                <CheckCircle2 className="h-3.5 w-3.5" /> Grounded in {artifact.citations.length} source(s)
              </span>
              <button
                type="button"
                onClick={() => void handleCopyMarkdown()}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
              >
                {copied ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                {copied ? "Copied" : "Copy MD"}
              </button>
              <button
                type="button"
                onClick={handleDownloadMarkdown}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-slate-700 hover:bg-slate-50"
              >
                <Download className="h-3.5 w-3.5" /> Download .md
              </button>
            </div>
          </div>

          {/* UNIT / SUBJECT STATS & MISSING-TOPIC ALERT */}
          {isHierarchical && artifact.content.stats && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3.5 py-2.5 text-xs">
                <div className="flex flex-wrap gap-3 text-slate-700">
                  <span>
                    <strong>{artifact.content.stats.total_units}</strong> unit(s)
                  </span>
                  <span>
                    <strong>{artifact.content.stats.supported_topics}</strong> / {artifact.content.stats.total_topics} topic(s) grounded
                  </span>
                  {(artifact.content.stats.missing_topics_count ?? 0) > 0 && (
                    <span className="font-semibold text-amber-700">
                      {artifact.content.stats.missing_topics_count} missing-material topic(s)
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2 text-[11px]">
                  <button
                    type="button"
                    onClick={() => {
                      const uAll: Record<number, boolean> = {};
                      const tAll: Record<string, boolean> = {};
                      hierarchicalUnits.forEach((u) => {
                        uAll[u.unit_number] = true;
                        (u.topics ?? []).forEach((t: any) => {
                          tAll[`${u.unit_number}_${t.topic_id || t.topic_title}`] = true;
                        });
                      });
                      setExpandedUnits(uAll);
                      setExpandedTopics(tAll);
                    }}
                    className="font-semibold text-indigo-600 hover:underline"
                  >
                    Expand All
                  </button>
                  <span className="text-slate-300">|</span>
                  <button
                    type="button"
                    onClick={() => {
                      setExpandedUnits({});
                      setExpandedTopics({});
                    }}
                    className="font-semibold text-slate-600 hover:underline"
                  >
                    Collapse All
                  </button>
                </div>
              </div>

              {(artifact.content.missing_topics ?? []).length > 0 && (
                <div className="rounded-lg border border-amber-200 bg-amber-50/80 px-3.5 py-2.5 text-xs text-amber-900">
                  <span className="font-semibold">Topics without uploaded materials (not fabricated): </span>
                  {(artifact.content.missing_topics as any[])
                    .slice(0, 8)
                    .map((mt) => `U${mt.unit_number}: ${mt.topic_title}`)
                    .join(" • ")}
                  {(artifact.content.missing_topics as any[]).length > 8
                    ? ` (+${(artifact.content.missing_topics as any[]).length - 8} more)`
                    : ""}
                </div>
              )}
            </div>
          )}

          {/* FLASHCARDS INTERACTIVE DECK (Topic, Unit, or Subject unified deduplicated deck) */}
          {mode === "flashcards" && (
            <div className="mx-auto max-w-2xl space-y-4">
              {cards.length === 0 ? (
                <p className="py-8 text-center text-xs text-slate-500">No distinct flashcards could be extracted from these notes.</p>
              ) : (
                <>
                  <div className="flex items-center justify-between text-xs text-slate-500">
                    <span>
                      Card {cardIdx + 1} of {cards.length}
                      {activeCard?.topic_title ? ` • ${activeCard.topic_title}` : ""}
                    </span>
                    <span className="rounded-full border border-slate-200 px-2.5 py-0.5 font-medium capitalize text-slate-700">
                      {activeCard?.confidence_label === "known"
                        ? `Known • Next in ${activeCard.interval_days}d`
                        : activeCard?.confidence_label === "needs_revision"
                        ? "Needs Revision"
                        : "Unreviewed"}
                    </span>
                  </div>

                  <div
                    onClick={() => setFlipped((f) => !f)}
                    className={`flex min-h-[220px] cursor-pointer flex-col justify-between rounded-2xl border p-6 shadow-sm transition-all ${
                      flipped ? "border-indigo-300 bg-indigo-50/70" : "border-slate-200 bg-slate-50/50 hover:border-indigo-200"
                    }`}
                  >
                    <div className="flex items-center justify-between text-[11px] font-bold uppercase tracking-wider text-indigo-600">
                      <span>{flipped ? "Answer" : "Recall Prompt"}</span>
                      <span className="inline-flex items-center gap-1 text-slate-400">
                        <RotateCw className="h-3 w-3" /> Click card to flip
                      </span>
                    </div>

                    <p className="my-4 text-center text-base font-semibold leading-relaxed text-slate-900">
                      {flipped ? activeCard?.back : activeCard?.front}
                    </p>

                    <p className="text-center text-[11px] text-slate-400">Source: {activeCard?.citation}</p>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => {
                          setCardIdx((i) => Math.max(0, i - 1));
                          setFlipped(false);
                        }}
                        disabled={cardIdx === 0}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                      >
                        <ChevronLeft className="h-3.5 w-3.5" /> Previous
                      </button>
                      <button
                        onClick={() => {
                          setCardIdx((i) => Math.min(cards.length - 1, i + 1));
                          setFlipped(false);
                        }}
                        disabled={cardIdx >= cards.length - 1}
                        className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                      >
                        Next <ChevronRight className="h-3.5 w-3.5" />
                      </button>
                    </div>

                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => void handleFlashcardReview("needs_revision")}
                        disabled={reviewing}
                        className="rounded-lg border border-amber-300 bg-amber-50 px-3.5 py-1.5 text-xs font-semibold text-amber-800 hover:bg-amber-100 disabled:opacity-50"
                      >
                        Needs Revision
                      </button>
                      <button
                        onClick={() => void handleFlashcardReview("known")}
                        disabled={reviewing}
                        className="rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                      >
                        Known
                      </button>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}

          {/* SINGLE TOPIC VIEW */}
          {!isHierarchical && mode !== "flashcards" && (
            <TopicModeBody
              mode={mode}
              data={artifact.content}
              title={artifact.concept_title}
              revisionQuestions={artifact.content.revision_questions}
            />
          )}

          {/* HIERARCHICAL UNIT / SUBJECT COLLAPSIBLE ACCORDION VIEW */}
          {isHierarchical && (
            <div className="space-y-4">
              {hierarchicalUnits.map((unit) => {
                const uOpen = Boolean(expandedUnits[unit.unit_number]);
                return (
                  <div key={unit.unit_number} className="overflow-hidden rounded-xl border border-slate-200">
                    <button
                      type="button"
                      onClick={() => setExpandedUnits((p) => ({ ...p, [unit.unit_number]: !uOpen }))}
                      className="flex w-full items-center justify-between bg-slate-50 px-4 py-3 text-left hover:bg-slate-100"
                    >
                      <div className="flex items-center gap-2">
                        {uOpen ? (
                          <ChevronDown className="h-4 w-4 text-slate-600" />
                        ) : (
                          <ChevronRight className="h-4 w-4 text-slate-600" />
                        )}
                        <span className="text-sm font-bold text-slate-900">
                          Unit {unit.unit_number}: {unit.unit_title}
                        </span>
                      </div>
                      <span className="text-[11px] text-slate-500">
                        {unit.supported_count} supported • {unit.missing_count} missing
                      </span>
                    </button>

                    {uOpen && (
                      <div className="divide-y divide-slate-100 bg-white">
                        {(unit.topics ?? []).map((tp: any) => {
                          const tKey = `${unit.unit_number}_${tp.topic_id || tp.topic_title}`;
                          const tOpen = Boolean(expandedTopics[tKey]);
                          return (
                            <div key={tKey} className="p-4">
                              <button
                                type="button"
                                onClick={() => setExpandedTopics((p) => ({ ...p, [tKey]: !tOpen }))}
                                className="flex w-full items-center justify-between text-left"
                              >
                                <div className="flex flex-wrap items-center gap-2">
                                  {tOpen ? (
                                    <ChevronDown className="h-3.5 w-3.5 text-slate-500" />
                                  ) : (
                                    <ChevronRight className="h-3.5 w-3.5 text-slate-500" />
                                  )}
                                  <span className="text-xs font-bold text-slate-900">{tp.topic_title}</span>
                                  {tp.insufficient_evidence ? (
                                    <span className="rounded bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                                      Material Missing
                                    </span>
                                  ) : (
                                    <span className="rounded bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                                      {tp.citations?.length ?? 0} citation(s)
                                    </span>
                                  )}
                                </div>
                                {tp.subtopics?.length > 0 && (
                                  <span className="text-[11px] text-slate-400">{tp.subtopics.length} subtopics</span>
                                )}
                              </button>

                              {tOpen && (
                                <div className="mt-3 pl-5">
                                  {tp.insufficient_evidence ? (
                                    <p className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
                                      {tp.message}
                                    </p>
                                  ) : mode === "flashcards" ? (
                                    <ul className="space-y-2 text-xs">
                                      {(tp.data?.cards ?? []).map((fc: any, fi: number) => (
                                        <li key={fi} className="rounded-lg border border-slate-200 bg-slate-50 p-2.5">
                                          <p className="font-semibold text-slate-900">{fc.front}</p>
                                          <p className="mt-1 text-slate-700">{fc.back}</p>
                                        </li>
                                      ))}
                                    </ul>
                                  ) : (
                                    <TopicModeBody
                                      mode={mode}
                                      data={tp.data || {}}
                                      title={tp.topic_title}
                                      revisionQuestions={tp.revision_questions}
                                    />
                                  )}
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

          {/* Grounded Citations Footer */}
          {artifact.citations.length > 0 && (
            <div className="border-t border-slate-100 pt-3">
              <p className="text-[11px] font-semibold text-slate-500">Supporting Study Materials:</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {artifact.citations.map((c, idx) => (
                  <span key={idx} className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700">
                    {c}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
