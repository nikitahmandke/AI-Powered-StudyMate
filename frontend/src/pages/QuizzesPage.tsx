import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Award, CheckCircle2, HelpCircle, Loader2, Sparkles, XCircle } from "lucide-react";
import { api, ApiError, subscribeJobEvents } from "../api/client";
import type {
  DocumentItem,
  JobSSEEventPayload,
  QuizDetail,
  QuizSubmitResponse,
  SubjectItem,
  SyllabusTopicDetail,
} from "../types/api";
import MaterialSourceSelector from "../components/MaterialSourceSelector";

type AssessmentType = "mcq" | "short_answer" | "descriptive" | "conceptual" | "comparison" | "application";

const TYPE_LABELS: Record<string, string> = {
  mcq: "Multiple Choice (MCQ)",
  short_answer: "Short Answer",
  descriptive: "Descriptive",
  conceptual: "Conceptual",
  comparison: "Comparison",
  application: "Application / Scenario",
};

export default function QuizzesPage() {
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [subjectTopics, setSubjectTopics] = useState<SyllabusTopicDetail[]>([]);
  const [quizzes, setQuizzes] = useState<QuizDetail[]>([]);
  const [activeQuiz, setActiveQuiz] = useState<QuizDetail | null>(null);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [submission, setSubmission] = useState<QuizSubmitResponse | null>(null);

  // Hierarchical generator controls
  const [subjectId, setSubjectId] = useState("");
  const [unitFilter, setUnitFilter] = useState<string>("");
  const [topicId, setTopicId] = useState("");
  const [difficulty, setDifficulty] = useState<"easy" | "medium" | "hard">("medium");
  const [quizType, setQuizType] = useState<AssessmentType>("mcq");
  const [numQ, setNumQ] = useState(4);
  const [useBackground, setUseBackground] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [liveJob, setLiveJob] = useState<JobSSEEventPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [sList, qList, dList] = await Promise.all([
        api.listSubjects(),
        api.listQuizzes(),
        api.listDocuments().catch(() => [] as DocumentItem[]),
      ]);
      setSubjects(sList);
      setDocuments(dList);
      setQuizzes(qList.filter((q) => q.quiz_type !== "flashcard"));
      if (!subjectId && sList.length > 0) {
        setSubjectId(sList[0].id);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load quizzes.");
    }
  }, [subjectId]);

  useEffect(() => {
    void loadAll();
    return () => unsubRef.current?.();
  }, [loadAll]);

  useEffect(() => {
    setSelectedDocIds([]);
    if (!subjectId) {
      setSubjectTopics([]);
      setUnitFilter("");
      setTopicId("");
      return;
    }
    api
      .getSubjectCoverage(subjectId)
      .then((rep) => {
        setSubjectTopics(rep.topics);
        setUnitFilter("");
        setTopicId("");
      })
      .catch(() => {
        setSubjectTopics([]);
      });
  }, [subjectId]);

  const unitOptions = useMemo(() => {
    const map = new Map<number, string>();
    for (const t of subjectTopics) {
      if (!map.has(t.unit_number)) {
        map.set(t.unit_number, t.unit_title);
      }
    }
    return Array.from(map.entries()).sort((a, b) => a[0] - b[0]);
  }, [subjectTopics]);

  const filteredTopics = useMemo(() => {
    const uNum = unitFilter ? Number(unitFilter) : null;
    return subjectTopics.filter((t) => (uNum !== null ? t.unit_number === uNum : true));
  }, [subjectTopics, unitFilter]);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmission(null);
    setAnswers({});
    setGenerating(true);
    unsubRef.current?.();

    try {
      const res = await api.generateQuiz({
        subject_id: subjectId || null,
        unit_number: !topicId && unitFilter ? Number(unitFilter) : null,
        topic_id: topicId || null,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        difficulty,
        quiz_type: quizType,
        num_questions: numQ,
        background: useBackground,
      });

      if (res.job_id) {
        setLiveJob({
          job_id: res.job_id,
          job_type: "quiz_generation",
          status: "queued",
          progress_pct: 5,
          current_step: "queued_for_quiz_generation",
          thread_id: "",
        });
        unsubRef.current = subscribeJobEvents(res.job_id, (ev) => {
          setLiveJob(ev);
          if (ev.status === "completed") {
            setGenerating(false);
            const createdQuizId = ev.result?.quiz_id as string | undefined;
            void loadAll();
            if (createdQuizId) {
              void api.getQuiz(createdQuizId).then((q) => setActiveQuiz(q));
            }
          } else if (ev.status === "failed") {
            setGenerating(false);
            setError(ev.error_message || "Quiz generation failed.");
          }
        });
      } else {
        setGenerating(false);
        setActiveQuiz(res);
        await loadAll();
      }
    } catch (err) {
      setGenerating(false);
      setError(err instanceof ApiError ? err.message : "Could not generate quiz.");
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeQuiz?.quiz_id) return;
    setError(null);
    setSubmitting(true);
    try {
      const res = await api.submitQuiz(activeQuiz.quiz_id, answers);
      setSubmission(res);
      await loadAll();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Quiz submission failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Topic Quizzes &amp; Assessments</h1>
        <p className="mt-1 text-sm text-slate-500">
          Generate grounded MCQ, short-answer, descriptive, comparison, and application questions scoped to any Subject, Unit, Topic, or Subtopic.
        </p>
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}

      {/* Cascading Generator Controls */}
      <form onSubmit={handleGenerate} className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-6">
          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Subject</label>
            <select
              value={subjectId}
              onChange={(e) => setSubjectId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs"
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
            <label className="mb-1 block text-xs font-semibold text-slate-700">Unit</label>
            <select
              value={unitFilter}
              disabled={!subjectId}
              onChange={(e) => {
                setUnitFilter(e.target.value);
                setTopicId("");
              }}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs disabled:bg-slate-50"
            >
              <option value="">All Units</option>
              {unitOptions.map(([uNum, uTitle]) => (
                <option key={uNum} value={uNum}>
                  Unit {uNum}: {uTitle}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Topic / Subtopic</label>
            <select
              value={topicId}
              disabled={!subjectId}
              onChange={(e) => setTopicId(e.target.value)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs disabled:bg-slate-50"
            >
              <option value="">All in {unitFilter ? `Unit ${unitFilter}` : "Subject"}</option>
              {filteredTopics.map((t) => (
                <option key={t.topic_id} value={t.topic_id}>
                  {t.node_level === "subtopic" ? "  └ " : ""}
                  {t.topic_title} ({t.material_coverage_status})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Question Type</label>
            <select
              value={quizType}
              onChange={(e) => setQuizType(e.target.value as AssessmentType)}
              className="w-full rounded-lg border border-slate-300 px-2.5 py-2 text-xs"
            >
              {(Object.keys(TYPE_LABELS) as AssessmentType[]).map((k) => (
                <option key={k} value={k}>
                  {TYPE_LABELS[k]}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-semibold text-slate-700">Difficulty &amp; Count</label>
            <div className="flex gap-2">
              <select
                value={difficulty}
                onChange={(e) => setDifficulty(e.target.value as "easy" | "medium" | "hard")}
                className="flex-1 rounded-lg border border-slate-300 px-2 py-2 text-xs"
              >
                <option value="easy">Easy</option>
                <option value="medium">Medium</option>
                <option value="hard">Hard</option>
              </select>
              <input
                type="number"
                min={1}
                max={10}
                value={numQ}
                onChange={(e) => setNumQ(Number(e.target.value))}
                className="w-16 rounded-lg border border-slate-300 px-2 py-2 font-mono text-xs"
              />
            </div>
          </div>

          <div className="flex flex-col justify-end gap-1.5">
            <label className="flex items-center gap-1.5 text-[11px] text-slate-600">
              <input
                type="checkbox"
                checked={useBackground}
                onChange={(e) => setUseBackground(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600"
              />
              Background job
            </label>
            <button
              type="submit"
              disabled={generating}
              className="flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {generating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
              {generating ? "Generating..." : "Generate Quiz"}
            </button>
          </div>
        </div>
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3">
          <MaterialSourceSelector
            documents={documents}
            subjectId={subjectId || undefined}
            selectedDocIds={selectedDocIds}
            onChange={setSelectedDocIds}
            compactLabel="Material Source"
          />
          <span className="text-[11px] text-slate-400">
            Scope quizzes to specific YouTube lectures, handwritten notes, or documents.
          </span>
        </div>

        {liveJob && (
          <div className="mt-4 rounded-lg border border-indigo-200 bg-indigo-50 p-3 text-xs">
            <div className="flex justify-between font-semibold text-indigo-900">
              <span>{liveJob.current_step.replace(/_/g, " ")}</span>
              <span className="font-mono">{liveJob.progress_pct.toFixed(0)}%</span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-indigo-200">
              <div className="h-full bg-indigo-600 transition-all" style={{ width: `${liveJob.progress_pct}%` }} />
            </div>
          </div>
        )}
      </form>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Saved Quizzes List */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h2 className="mb-3 text-sm font-bold text-slate-900">Your Assessments ({quizzes.length})</h2>
          {quizzes.length === 0 ? (
            <p className="text-xs text-slate-500">Select a unit/topic above and generate your first grounded quiz.</p>
          ) : (
            <div className="max-h-[460px] space-y-2 overflow-y-auto scrollbar-thin">
              {quizzes.map((q) => (
                <button
                  key={q.quiz_id}
                  onClick={() => {
                    setActiveQuiz(q);
                    setSubmission(null);
                    setAnswers({});
                  }}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2.5 text-left text-xs transition ${
                    activeQuiz?.quiz_id === q.quiz_id ? "border-indigo-500 bg-indigo-50" : "border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <div>
                    <p className="font-bold uppercase text-slate-800">
                      {q.quiz_type.replace("_", " ")} &bull; {q.difficulty}
                    </p>
                    <p className="text-[11px] text-slate-500">{q.question_count} grounded questions</p>
                  </div>
                  <HelpCircle className="h-4 w-4 text-indigo-500" />
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Quiz Runner & Feedback */}
        <div className="lg:col-span-2">
          {!activeQuiz ? (
            <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-xs text-slate-500">
              Select a quiz on the left or generate a new one above to begin practicing.
            </div>
          ) : (
            <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              {activeQuiz.warning_message && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-900">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                  <span>{activeQuiz.warning_message}</span>
                </div>
              )}

              {activeQuiz.question_count === 0 ? (
                <p className="rounded-lg bg-slate-50 p-4 text-xs text-slate-600">
                  No validated questions could be generated from available materials for that topic. Upload notes first or select a covered topic.
                </p>
              ) : (
                <>
                  {submission && (
                    <div className="rounded-xl border border-indigo-200 bg-indigo-50 p-4">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Award className="h-5 w-5 text-indigo-700" />
                          <span className="text-base font-bold text-indigo-950">
                            Score: {submission.score_pct.toFixed(1)}%
                          </span>
                        </div>
                        <span className="rounded-full bg-white px-3 py-1 text-xs font-bold uppercase text-indigo-800">
                          Mastery: {submission.mastery_status}
                          {typeof submission.mastery_score === "number"
                            ? ` (${(submission.mastery_score * 100).toFixed(0)}%)`
                            : ""}
                        </span>
                      </div>
                      <p className="mt-2 text-xs text-indigo-900">
                        Recommended Next Difficulty: <strong className="uppercase">{submission.recommended_difficulty}</strong>
                        {submission.plan_updated ? " • Study Planner updated with spaced revisions." : ""}
                      </p>
                      {Boolean(submission.next_quiz?.quiz_id) && (
                        <button
                          onClick={() => {
                            void api.getQuiz(String(submission.next_quiz!.quiz_id)).then((nq) => {
                              setActiveQuiz(nq);
                              setSubmission(null);
                              setAnswers({});
                            });
                          }}
                          className="mt-2.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700"
                        >
                          Practice Follow-up ({String(submission.next_quiz?.difficulty ?? "easy")}) Quiz &rarr;
                        </button>
                      )}
                    </div>
                  )}

                  <form onSubmit={handleSubmit} className="space-y-4">
                    {activeQuiz.questions.map((q, idx) => {
                      const fb = submission?.question_results.find((r) => r.question_id === q.question_id);
                      const pts = fb?.points_earned ?? (fb?.is_correct ? 1 : 0);
                      const isPartial = fb && pts > 0 && pts < 1;

                      return (
                        <div key={q.question_id} className="rounded-lg border border-slate-200 p-4">
                          <div className="flex items-start justify-between gap-2">
                            <p className="text-sm font-semibold text-slate-900">
                              {idx + 1}. {q.question_text}
                            </p>
                            <span className="shrink-0 rounded bg-slate-100 px-2 py-0.5 font-mono text-[10px] text-slate-600">
                              {q.source_citation}
                            </span>
                          </div>

                          {q.options.length > 0 ? (
                            <div className="mt-3 space-y-2">
                              {q.options.map((opt) => (
                                <label
                                  key={opt}
                                  className={`flex cursor-pointer items-center gap-2.5 rounded-lg border px-3 py-2 text-xs transition ${
                                    answers[q.question_id] === opt
                                      ? "border-indigo-500 bg-indigo-50 font-medium text-indigo-950"
                                      : "border-slate-200 hover:bg-slate-50"
                                  }`}
                                >
                                  <input
                                    type="radio"
                                    name={q.question_id}
                                    value={opt}
                                    disabled={Boolean(submission)}
                                    checked={answers[q.question_id] === opt}
                                    onChange={() => setAnswers((prev) => ({ ...prev, [q.question_id]: opt }))}
                                    className="text-indigo-600"
                                  />
                                  <span>{opt}</span>
                                </label>
                              ))}
                            </div>
                          ) : (
                            <textarea
                              rows={3}
                              disabled={Boolean(submission)}
                              value={answers[q.question_id] || ""}
                              onChange={(e) => setAnswers((prev) => ({ ...prev, [q.question_id]: e.target.value }))}
                              placeholder="Write your answer using key concepts from your study notes..."
                              className="mt-3 w-full rounded-lg border border-slate-300 p-2.5 text-xs focus:border-indigo-500 focus:outline-none"
                            />
                          )}

                          {fb && (
                            <div
                              className={`mt-3 rounded-lg border p-3 text-xs ${
                                isPartial
                                  ? "border-amber-200 bg-amber-50 text-amber-950"
                                  : fb.is_correct
                                  ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                                  : "border-rose-200 bg-rose-50 text-rose-900"
                              }`}
                            >
                              <div className="flex items-center justify-between gap-1.5 font-bold">
                                <span className="flex items-center gap-1.5">
                                  {fb.is_correct ? <CheckCircle2 className="h-4 w-4" /> : <XCircle className="h-4 w-4" />}
                                  <span>
                                    {isPartial
                                      ? `Partial Credit (${(pts * 100).toFixed(0)}%)`
                                      : fb.is_correct
                                      ? "Correct"
                                      : "Needs Review"}
                                  </span>
                                </span>
                                {fb.feedback_note && <span className="font-normal opacity-80">{fb.feedback_note}</span>}
                              </div>
                              <p className="mt-1.5">
                                <strong>Expected Answer:</strong> {fb.correct_answer}
                              </p>
                              <p className="mt-1 text-[11px] opacity-90">{fb.explanation}</p>
                            </div>
                          )}
                        </div>
                      );
                    })}

                    {!submission && (
                      <button
                        type="submit"
                        disabled={submitting}
                        className="flex w-full items-center justify-center gap-2 rounded-lg bg-indigo-600 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
                        {submitting ? "Grading & Updating Progress..." : "Submit Quiz for Feedback"}
                      </button>
                    )}
                  </form>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
