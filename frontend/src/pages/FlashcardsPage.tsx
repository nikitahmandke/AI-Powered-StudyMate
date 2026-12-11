import React, { useCallback, useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Layers, Loader2, RotateCw, Sparkles } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { QuizDetail, SubjectItem, SyllabusTopicDetail } from "../types/api";

export default function FlashcardsPage() {
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [topics, setTopics] = useState<SyllabusTopicDetail[]>([]);
  const [decks, setDecks] = useState<QuizDetail[]>([]);
  const [activeDeck, setActiveDeck] = useState<QuizDetail | null>(null);
  const [cardIdx, setCardIdx] = useState(0);
  const [flipped, setFlipped] = useState(false);

  const [subjectId, setSubjectId] = useState("");
  const [topicId, setTopicId] = useState("");
  const [numCards, setNumCards] = useState(4);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDecks = useCallback(async () => {
    try {
      const [sList, allQ, prog] = await Promise.all([
        api.listSubjects(),
        api.listQuizzes(),
        api.getProgressOverview(),
      ]);
      setSubjects(sList);
      setTopics(prog.topics);
      const fc = allQ.filter((q) => q.quiz_type === "flashcard");
      setDecks(fc);
      if (fc.length > 0 && !activeDeck) {
        setActiveDeck(fc[0]);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load flashcards.");
    }
  }, [activeDeck]);

  useEffect(() => {
    void loadDecks();
  }, [loadDecks]);

  const handleGenerate = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      const created = await api.generateQuiz({
        subject_id: subjectId || null,
        topic_id: topicId || null,
        difficulty: "medium",
        quiz_type: "flashcard",
        num_questions: numCards,
        background: false,
      });
      setActiveDeck(created);
      setCardIdx(0);
      setFlipped(false);
      await loadDecks();
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not generate flashcards.");
    } finally {
      setBusy(false);
    }
  };

  const currentCard = activeDeck?.questions[cardIdx];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Grounded Revision Flashcards</h1>
        <p className="mt-1 text-sm text-slate-500">
          Every flashcard answer and citation traces directly back to verified chunks in your uploaded study notes.
        </p>
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}

      <form onSubmit={handleGenerate} className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
          <select
            value={subjectId}
            onChange={(e) => setSubjectId(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
          >
            <option value="">Any Subject</option>
            {subjects.map((s) => (
              <option key={s.id} value={s.id}>
                {s.code} — {s.name}
              </option>
            ))}
          </select>

          <select
            value={topicId}
            onChange={(e) => setTopicId(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-2 text-xs"
          >
            <option value="">Any Topic</option>
            {topics.map((t) => (
              <option key={t.topic_id} value={t.topic_id}>
                U{t.unit_number}: {t.topic_title}
              </option>
            ))}
          </select>

          <input
            type="number"
            min={1}
            max={10}
            value={numCards}
            onChange={(e) => setNumCards(Number(e.target.value))}
            className="rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs"
          />

          <button
            type="submit"
            disabled={busy}
            className="flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          >
            {busy ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            Generate Deck
          </button>
        </div>
      </form>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <h2 className="mb-3 flex items-center gap-2 text-sm font-bold text-slate-900">
            <Layers className="h-4 w-4 text-indigo-600" /> Decks ({decks.length})
          </h2>
          {decks.length === 0 ? (
            <p className="text-xs text-slate-500">No flashcard decks yet. Generate your first deck above.</p>
          ) : (
            <div className="space-y-2">
              {decks.map((d, i) => (
                <button
                  key={d.quiz_id}
                  onClick={() => {
                    setActiveDeck(d);
                    setCardIdx(0);
                    setFlipped(false);
                  }}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2.5 text-left text-xs ${
                    activeDeck?.quiz_id === d.quiz_id
                      ? "border-indigo-500 bg-indigo-50 font-semibold text-indigo-950"
                      : "border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <span>Deck #{decks.length - i}</span>
                  <span className="font-mono text-slate-500">{d.question_count} cards</span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="lg:col-span-2">
          {!activeDeck || !currentCard ? (
            <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-xs text-slate-500">
              Select or generate a flashcard deck to start active recall practice.
            </div>
          ) : (
            <div className="space-y-4">
              <div
                onClick={() => setFlipped((f) => !f)}
                className="flex min-h-[260px] cursor-pointer flex-col justify-between rounded-2xl border-2 border-indigo-200 bg-white p-8 shadow-sm transition hover:border-indigo-400"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="rounded-full bg-indigo-100 px-3 py-1 font-semibold text-indigo-800">
                    {flipped ? "BACK • GROUNDED ANSWER" : "FRONT • PROMPT"}
                  </span>
                  <span className="font-mono text-slate-500">
                    Card {cardIdx + 1} / {activeDeck.questions.length}
                  </span>
                </div>

                <div className="my-6 text-center">
                  {!flipped ? (
                    <p className="text-lg font-bold text-slate-900">{currentCard.question_text}</p>
                  ) : (
                    <div className="space-y-3">
                      <p className="text-base font-semibold text-emerald-900">
                        {currentCard.correct_answer || "See citation snippet below."}
                      </p>
                      {currentCard.explanation && (
                        <p className="text-xs text-slate-600">{currentCard.explanation}</p>
                      )}
                    </div>
                  )}
                </div>

                <div className="flex items-center justify-between border-t border-slate-100 pt-3 text-xs text-slate-500">
                  <span className="font-mono">{currentCard.source_citation}</span>
                  <span className="inline-flex items-center gap-1 font-semibold text-indigo-600">
                    <RotateCw className="h-3.5 w-3.5" /> Click card to flip
                  </span>
                </div>
              </div>

              <div className="flex items-center justify-between">
                <button
                  disabled={cardIdx === 0}
                  onClick={() => {
                    setCardIdx((i) => Math.max(0, i - 1));
                    setFlipped(false);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-40"
                >
                  <ChevronLeft className="h-4 w-4" /> Previous
                </button>
                <button
                  disabled={cardIdx >= activeDeck.questions.length - 1}
                  onClick={() => {
                    setCardIdx((i) => Math.min(activeDeck.questions.length - 1, i + 1));
                    setFlipped(false);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-40"
                >
                  Next <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
