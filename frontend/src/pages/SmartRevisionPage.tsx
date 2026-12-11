import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FileSpreadsheet,
  GitBranch,
  KeyRound,
  Layers,
  Loader2,
  RefreshCw,
  RotateCw,
  Sparkles,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import MermaidDiagram from "../components/MermaidDiagram";
import MaterialSourceSelector from "../components/MaterialSourceSelector";
import type { DocumentItem, RevisionArtifact, RevisionMode, SubjectItem, SyllabusCoverageResponse } from "../types/api";

const MODES: { id: RevisionMode; label: string; desc: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: "keywords", label: "Key Concepts", desc: "Terminology, acronyms & essential points", icon: KeyRound },
  { id: "summary", label: "Concept Summary", desc: "Definition, components, working & examples", icon: BookOpen },
  { id: "visual", label: "Visual Revision", desc: "Flowcharts, concept maps & comparisons", icon: GitBranch },
  { id: "flashcards", label: "Flashcards", desc: "Active recall with SM-2 spaced repetition", icon: Layers },
  { id: "cheatsheet", label: "Quick Sheet", desc: "Compact exam-prep revision sheet", icon: FileSpreadsheet },
];

export default function SmartRevisionPage() {
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [subjectId, setSubjectId] = useState("");
  const [coverage, setCoverage] = useState<SyllabusCoverageResponse | null>(null);
  const [selectedUnit, setSelectedUnit] = useState<number | "">("");
  const [selectedMainTopicId, setSelectedMainTopicId] = useState("");
  const [selectedSubtopicId, setSelectedSubtopicId] = useState("");
  const [mode, setMode] = useState<RevisionMode>("summary");

  const [artifact, setArtifact] = useState<RevisionArtifact | null>(null);
  const [loading, setLoading] = useState(true);
  const [generating, setGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  // Flashcard interactive state
  const [cardIdx, setCardIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [reviewing, setReviewing] = useState(false);

  useEffect(() => {
    Promise.all([api.listSubjects(), api.listDocuments().catch(() => [] as DocumentItem[])])
      .then(([list, docs]) => {
        setSubjects(list);
        setDocuments(docs);
        if (list.length > 0) setSubjectId(list[0].id);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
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

  const effectiveTopicId = selectedSubtopicId || selectedMainTopicId || undefined;

  const fetchOrGenerate = useCallback(
    async (forceRefresh: boolean = false) => {
      if (!subjectId && !effectiveTopicId) return;
      setGenerating(true);
      setError(null);
      setStatusMsg(null);
      setCardIdx(0);
      setFlipped(false);
      try {
        const res = await api.generateRevision({
          subject_id: subjectId || undefined,
          topic_id: effectiveTopicId,
          unit_number: selectedUnit === "" ? undefined : selectedUnit,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
          mode,
          force_refresh: forceRefresh,
        });
        setArtifact(res);
      } catch (err) {
        setError(err instanceof ApiError ? err.message : "Failed to generate revision workspace resource.");
      } finally {
        setGenerating(false);
      }
    },
    [subjectId, effectiveTopicId, selectedUnit, selectedDocIds, mode]
  );

  useEffect(() => {
    if (!subjectId) return;
    // Wait for auto-selected main topic when unit has parsed topics to avoid firing a duplicate unit-level call first
    if (mainTopics.length > 0 && !effectiveTopicId) return;
    if (effectiveTopicId || selectedUnit !== "") {
      void fetchOrGenerate(false);
    }
  }, [subjectId, effectiveTopicId, selectedUnit, mainTopics.length, mode, fetchOrGenerate]);

  const handleFlashcardReview = async (label: "known" | "needs_revision") => {
    const cards: any[] = artifact?.content?.cards ?? [];
    const current = cards[cardIdx];
    if (!current) return;
    setReviewing(true);
    setStatusMsg(null);
    try {
      const res = await api.reviewFlashcard({
        artifact_id: artifact?.id,
        topic_id: effectiveTopicId,
        card_key: current.card_key,
        front: current.front,
        back: current.back,
        confidence_label: label,
      });
      setStatusMsg(res.note);
      // Update local card state immediately and advance smoothly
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

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-xs text-slate-500">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" /> Loading Smart Revision workspace...
      </div>
    );
  }

  const cards: any[] = artifact?.content?.cards ?? [];
  const activeCard = cards[cardIdx];

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Smart Revision</h1>
          <p className="mt-1 text-sm text-slate-500">
            Concept-oriented revision grounded strictly in your uploaded study materials with SM-2 spaced repetition.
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
            value={selectedUnit}
            onChange={(e) => setSelectedUnit(e.target.value ? Number(e.target.value) : "")}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
          >
            <option value="">All Units</option>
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
            value={selectedMainTopicId}
            onChange={(e) => {
              setSelectedMainTopicId(e.target.value);
              setSelectedSubtopicId("");
            }}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs"
          >
            {mainTopics.length === 0 ? (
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
            value={selectedSubtopicId}
            onChange={(e) => setSelectedSubtopicId(e.target.value)}
            disabled={subtopics.length === 0}
            className="w-full rounded-lg border border-slate-300 px-3 py-2 text-xs disabled:bg-slate-50"
          >
            <option value="">Entire Main Topic</option>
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
        <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-16 text-xs text-slate-500">
          <Loader2 className="mb-2 h-6 w-6 animate-spin text-indigo-600" />
          Building grounded {MODES.find((m) => m.id === mode)?.label} resource...
        </div>
      ) : !artifact ? (
        <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-xs text-slate-500">
          Select a subject and syllabus topic above to open Smart Revision.
        </div>
      ) : artifact.insufficient_evidence ? (
        <div className="rounded-xl border border-amber-200 bg-amber-50 p-6 text-amber-900">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
            <div>
              <h2 className="text-sm font-bold">Study Material Missing for "{artifact.concept_title}"</h2>
              <p className="mt-1 text-xs leading-relaxed">
                {artifact.message ??
                  "No grounded study material chunks match this topic yet. Upload relevant notes in the Material Library before generating revision resources."}
              </p>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-5 rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <div>
              <span className="text-[11px] font-semibold uppercase tracking-wider text-indigo-600">
                {MODES.find((m) => m.id === mode)?.label}
              </span>
              <h2 className="text-lg font-bold text-slate-900">{artifact.concept_title}</h2>
            </div>
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-medium text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5" /> Grounded in {artifact.citations.length} source(s)
            </span>
          </div>

          {/* MODE A: KEY CONCEPTS & KEYWORDS */}
          {mode === "keywords" && (
            <div className="space-y-5">
              {(artifact.content.terms ?? []).length > 0 && (
                <div>
                  <h3 className="mb-2.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                    Important Terminology & Full Forms
                  </h3>
                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    {artifact.content.terms.map((t: any, i: number) => (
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

              {(artifact.content.formulas ?? []).length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-500">Formulas & Expressions</h3>
                  <ul className="space-y-1.5">
                    {artifact.content.formulas.map((f: any, i: number) => (
                      <li key={i} className="rounded-lg border border-indigo-200 bg-indigo-50/60 px-3 py-2 font-mono text-xs text-indigo-950">
                        {f.expression} <span className="ml-2 font-sans text-[10px] text-slate-500">({f.citation})</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {(artifact.content.essential_points ?? []).length > 0 && (
                <div>
                  <h3 className="mb-2 text-xs font-bold uppercase tracking-wider text-slate-500">Essential Revision Points</h3>
                  <ul className="space-y-1.5 text-xs text-slate-700">
                    {artifact.content.essential_points.map((ep: any, i: number) => (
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

          {/* MODE B: CONCEPT SUMMARY */}
          {mode === "summary" && (
            <div className="space-y-4 text-xs leading-relaxed text-slate-700">
              {artifact.content.definition && (
                <div className="rounded-lg border-l-4 border-indigo-600 bg-indigo-50/60 p-4">
                  <p className="text-[11px] font-bold uppercase tracking-wider text-indigo-700">Definition</p>
                  <p className="mt-1 text-sm font-medium text-slate-900">{artifact.content.definition}</p>
                </div>
              )}

              {artifact.content.core_idea && (
                <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5">
                  <p className="text-[11px] font-bold uppercase tracking-wider text-slate-600">Core Idea</p>
                  <p className="mt-1 text-slate-800">{artifact.content.core_idea}</p>
                </div>
              )}

              {(artifact.content.components ?? []).length > 0 && (
                <div>
                  <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-600">Important Components</p>
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                    {artifact.content.components.map((comp: any, i: number) => (
                      <div key={i} className="rounded-lg border border-slate-200 p-3">
                        <p className="font-bold text-slate-900">{comp.name}</p>
                        <p className="mt-1 text-slate-600">{comp.detail}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {(artifact.content.working_explanation ?? []).length > 0 && (
                <div>
                  <p className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-600">Working & Explanation</p>
                  <ul className="list-disc space-y-1.5 pl-5">
                    {artifact.content.working_explanation.map((w: any, i: number) => (
                      <li key={i}>
                        {w.point} <span className="text-[10px] text-slate-400">({w.citation})</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {(artifact.content.applications_examples ?? []).length > 0 && (
                <div>
                  <p className="mb-1.5 text-[11px] font-bold uppercase tracking-wider text-slate-600">Supported Examples & Tools</p>
                  <ul className="list-disc space-y-1 pl-5 text-slate-700">
                    {artifact.content.applications_examples.map((ex: any, i: number) => (
                      <li key={i}>{ex.example}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}

          {/* MODE C: VISUAL REVISION */}
          {mode === "visual" && (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg bg-slate-50 px-3.5 py-2.5 text-xs">
                <div>
                  <span className="rounded bg-indigo-100 px-2 py-0.5 font-semibold uppercase text-indigo-800">
                    {String(artifact.content.diagram_type ?? "concept_map").replace("_", " ")}
                  </span>
                  <span className="ml-2 text-slate-600">{artifact.content.rationale}</span>
                </div>
              </div>

              {artifact.content.table && (
                <div className="overflow-x-auto rounded-lg border border-slate-200">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-[11px] uppercase text-slate-600">
                      <tr>
                        {artifact.content.table.columns.map((col: string) => (
                          <th key={col} className="px-3.5 py-2.5 font-semibold">
                            {col}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {artifact.content.table.rows.map((row: string[], rIdx: number) => (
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

              {artifact.content.mermaid_code && (
                <MermaidDiagram code={artifact.content.mermaid_code} title={artifact.concept_title} />
              )}
            </div>
          )}

          {/* MODE D: TRADITIONAL FLASHCARDS WITH SM-2 */}
          {mode === "flashcards" && (
            <div className="mx-auto max-w-2xl space-y-4">
              {cards.length === 0 ? (
                <p className="py-8 text-center text-xs text-slate-500">No distinct flashcards could be extracted from these notes.</p>
              ) : (
                <>
                  <div className="flex items-center justify-between text-xs text-slate-500">
                    <span>
                      Card {cardIdx + 1} of {cards.length}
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

          {/* MODE E: QUICK REVISION SHEET */}
          {mode === "cheatsheet" && (
            <div className="space-y-4 text-xs text-slate-700">
              {artifact.content.one_line_summary && (
                <div className="rounded-lg bg-slate-900 p-4 text-white">
                  <p className="text-[10px] font-semibold uppercase tracking-wider text-indigo-300">Core Exam Takeaway</p>
                  <p className="mt-1 text-sm font-medium">{artifact.content.one_line_summary}</p>
                </div>
              )}

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-lg border border-slate-200 p-4">
                  <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-500">Must-Know Terms</p>
                  <ul className="space-y-1.5">
                    {(artifact.content.must_know_terms ?? []).map((t: any, i: number) => (
                      <li key={i}>
                        <span className="font-bold text-slate-900">{t.term}:</span> {t.definition}
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-lg border border-slate-200 p-4">
                  <p className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-500">Exam Checklist</p>
                  <ul className="list-disc space-y-1.5 pl-4">
                    {(artifact.content.exam_checklist ?? []).map((pt: string, i: number) => (
                      <li key={i}>{pt}</li>
                    ))}
                  </ul>
                  {(artifact.content.key_distinctions ?? []).length > 0 && (
                    <>
                      <p className="mb-1.5 mt-4 text-[11px] font-bold uppercase tracking-wider text-slate-500">Key Distinctions</p>
                      <ul className="list-disc space-y-1 pl-4 text-indigo-900">
                        {artifact.content.key_distinctions.map((d: string, i: number) => (
                          <li key={i}>{d}</li>
                        ))}
                      </ul>
                    </>
                  )}
                </div>
              </div>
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
