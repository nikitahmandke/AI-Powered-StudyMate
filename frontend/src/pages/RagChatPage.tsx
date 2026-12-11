import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  BookMarked,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Eye,
  Loader2,
  MessageSquarePlus,
  Send,
  ShieldAlert,
  Sparkles,
} from "lucide-react";
import { api, ApiError } from "../api/client";
import CitationPreviewModal, { type CitationPreviewTarget } from "../components/CitationPreviewModal";
import MaterialSourceSelector from "../components/MaterialSourceSelector";
import SimpleMarkdown from "../components/SimpleMarkdown";
import type { ChatMessageItem, ChatSessionSummary, DocumentItem, SubjectItem } from "../types/api";

export default function RagChatPage() {
  const [subjects, setSubjects] = useState<SubjectItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [sessions, setSessions] = useState<ChatSessionSummary[]>([]);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [subjectFilter, setSubjectFilter] = useState<string>("");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [lastScore, setLastScore] = useState<number | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [expandedCitations, setExpandedCitations] = useState<Record<string, boolean>>({});
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [previewTarget, setPreviewTarget] = useState<CitationPreviewTarget | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadSidebar = useCallback(async () => {
    try {
      const [sList, cList, dList] = await Promise.all([
        api.listSubjects(),
        api.listChatSessions(),
        api.listDocuments().catch(() => [] as DocumentItem[]),
      ]);
      setSubjects(sList);
      setSessions(cList);
      setDocuments(dList);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed to load assistant sessions.");
    }
  }, []);

  useEffect(() => {
    void loadSidebar();
  }, [loadSidebar]);

  useEffect(() => {
    api
      .getRagSuggestions(subjectFilter || undefined)
      .then(setSuggestions)
      .catch(() => setSuggestions([]));
  }, [subjectFilter]);

  const openSession = async (sessionId: string) => {
    setActiveSessionId(sessionId);
    setError(null);
    try {
      const msgs = await api.getSessionMessages(sessionId);
      setMessages(msgs);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not load conversation.");
    }
  };

  const submitQuestion = async (qText: string) => {
    const trimmed = qText.trim();
    if (!trimmed) return;
    setError(null);
    setAsking(true);
    try {
      const res = await api.askRag({
        question: trimmed,
        subject_id: subjectFilter || null,
        document_ids: selectedDocIds.length > 0 ? selectedDocIds : null,
        session_id: activeSessionId,
        top_k: 5,
      });
      setLastScore(res.retrieval_max_score);
      setActiveSessionId(res.session_id);
      setQuestion("");
      await Promise.all([loadSidebar(), openSession(res.session_id)]);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Study assistant query failed.");
    } finally {
      setAsking(false);
    }
  };

  const handleAsk = async (e: React.FormEvent) => {
    e.preventDefault();
    await submitQuestion(question);
  };

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1500);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">AI Study Assistant</h1>
          <p className="mt-1 text-sm text-slate-500">
            Ask conceptual, comparison, or exam-style questions answered strictly from your uploaded study notes with page/slide citations.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={subjectFilter}
            onChange={(e) => {
              setSubjectFilter(e.target.value);
              setSelectedDocIds([]);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium"
          >
            <option value="">All Subjects</option>
            {subjects.map((s) => (
              <option key={s.id} value={s.id}>
                {s.code} — {s.name}
              </option>
            ))}
          </select>
          <MaterialSourceSelector
            documents={documents}
            subjectId={subjectFilter || undefined}
            selectedDocIds={selectedDocIds}
            onChange={setSelectedDocIds}
            compactLabel="Sources"
          />
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-4">
        {/* Session History Sidebar */}
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
          <button
            onClick={() => {
              setActiveSessionId(null);
              setMessages([]);
              setLastScore(null);
            }}
            className="mb-3 flex w-full items-center justify-center gap-2 rounded-lg border border-indigo-200 bg-indigo-50 py-2 text-xs font-semibold text-indigo-700 hover:bg-indigo-100"
          >
            <MessageSquarePlus className="h-4 w-4" /> New Study Chat
          </button>

          <p className="mb-2 text-[11px] font-semibold uppercase text-slate-400">Recent Chats</p>
          <div className="max-h-96 space-y-1.5 overflow-y-auto scrollbar-thin">
            {sessions.length === 0 ? (
              <p className="text-xs text-slate-500">No chat history yet.</p>
            ) : (
              sessions.map((s) => (
                <button
                  key={s.id}
                  onClick={() => void openSession(s.id)}
                  className={`block w-full truncate rounded-lg px-3 py-2 text-left text-xs transition ${
                    activeSessionId === s.id
                      ? "bg-indigo-600 font-semibold text-white"
                      : "text-slate-700 hover:bg-slate-100"
                  }`}
                >
                  {s.title}
                </button>
              ))
            )}
          </div>
        </div>

        {/* Chat Thread */}
        <div className="flex h-[580px] flex-col rounded-xl border border-slate-200 bg-white shadow-sm lg:col-span-3">
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-2.5 text-xs text-slate-500">
            <span className="font-medium text-slate-600">
              Grounded in your subject materials &bull; Abstains when notes do not cover a topic
            </span>
            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="text-[11px] font-medium text-indigo-600 hover:text-indigo-800"
            >
              {showAdvanced ? "Hide Advanced" : "Advanced Details"}
            </button>
          </div>

          {showAdvanced && (
            <div className="flex items-center justify-between border-b border-slate-100 bg-slate-50 px-5 py-1.5 text-[11px] text-slate-600">
              <span>Hybrid BGE-small + BM25 + FLAN-T5 retrieval • Calibrated gate &ge; 0.50 • Injection sanitized</span>
              {lastScore !== null && (
                <span className="font-mono font-semibold text-indigo-700">Max cosine: {lastScore.toFixed(3)}</span>
              )}
            </div>
          )}

          <div className="flex-1 space-y-4 overflow-y-auto p-5 scrollbar-thin">
            {messages.length === 0 ? (
              <div className="flex h-full flex-col items-center justify-center text-center">
                <BookMarked className="mb-2 h-8 w-8 text-indigo-300" />
                <p className="text-sm font-semibold text-slate-700">Ask anything from your uploaded notes</p>
                <p className="mt-1 max-w-md text-xs text-slate-500">
                  Get structured definitions, step-by-step explanations, or side-by-side comparisons with slide/page sources.
                </p>
                {suggestions.length > 0 && (
                  <div className="mt-5 flex max-w-xl flex-wrap justify-center gap-2">
                    {suggestions.slice(0, 4).map((q, idx) => (
                      <button
                        key={idx}
                        type="button"
                        disabled={asking}
                        onClick={() => void submitQuestion(q)}
                        className="inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-800 transition hover:bg-indigo-100 disabled:opacity-50"
                      >
                        <Sparkles className="h-3 w-3" /> {q}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              messages.map((m) => {
                const isCitOpen = Boolean(expandedCitations[m.id]);
                return (
                  <div key={m.id} className={`flex flex-col ${m.role === "user" ? "items-end" : "items-start"}`}>
                    <div
                      className={`max-w-[88%] rounded-2xl px-4 py-3 ${
                        m.role === "user"
                          ? "bg-indigo-600 text-sm text-white"
                          : m.abstained
                          ? "border border-amber-300 bg-amber-50 text-amber-950"
                          : "border border-slate-200 bg-slate-50 text-slate-900"
                      }`}
                    >
                      {m.role === "assistant" && (
                        <div className="mb-1.5 flex items-center justify-between gap-4 text-[10px] font-bold uppercase tracking-wide opacity-80">
                          <span className="flex items-center gap-1.5">
                            {m.abstained ? (
                              <>
                                <ShieldAlert className="h-3.5 w-3.5 text-amber-600" /> Not Covered In Notes
                              </>
                            ) : (
                              <>
                                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" /> Grounded Answer
                              </>
                            )}
                          </span>
                          {!m.abstained && (
                            <button
                              type="button"
                              onClick={() => void handleCopy(m.id, m.content)}
                              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold text-slate-600 hover:bg-slate-200"
                            >
                              {copiedId === m.id ? (
                                <>
                                  <Check className="h-3 w-3 text-emerald-600" /> Copied
                                </>
                              ) : (
                                <>
                                  <Copy className="h-3 w-3" /> Copy
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      )}

                      {m.role === "user" ? (
                        <p className="whitespace-pre-wrap leading-relaxed">{m.content}</p>
                      ) : (
                        <SimpleMarkdown content={m.content} />
                      )}

                      {m.citations && m.citations.length > 0 && (
                        <div className="mt-3 border-t border-slate-200 pt-2">
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedCitations((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                            }
                            className="flex items-center gap-1 text-[11px] font-semibold text-indigo-700 hover:text-indigo-900"
                          >
                            {isCitOpen ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                            Sources ({m.citations.length}):{" "}
                            {m.citations
                              .slice(0, 3)
                              .map((c) => `${c.source_filename} ${c.reference_label}`)
                              .join(" • ")}
                          </button>

                          {isCitOpen && (
                            <div className="mt-2 space-y-2">
                              {m.citations.map((cit, i) => (
                                <div key={i} className="rounded-lg border border-slate-200 bg-white p-2.5 text-xs">
                                  <div className="flex flex-wrap items-center justify-between gap-2 font-semibold text-indigo-700">
                                    <span>
                                      {cit.source_filename} ({cit.reference_label})
                                    </span>
                                    <div className="flex items-center gap-1.5">
                                      <span className="rounded bg-emerald-100 px-1.5 py-0.5 font-mono text-[10px] text-emerald-800">
                                        {cit.doc_format.toUpperCase()}
                                      </span>
                                      {cit.timestamp_link && (
                                        <a
                                          href={cit.timestamp_link}
                                          target="_blank"
                                          rel="noopener noreferrer"
                                          className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[10px] font-semibold text-rose-700 hover:bg-rose-100"
                                        >
                                          <ExternalLink className="h-3 w-3" /> Open @ {cit.reference_label}
                                        </a>
                                      )}
                                      {cit.doc_id && (
                                        <button
                                          type="button"
                                          onClick={() =>
                                            setPreviewTarget({
                                              doc_id: cit.doc_id,
                                              source_filename: cit.source_filename,
                                              doc_format: cit.doc_format,
                                              reference_label: cit.reference_label,
                                              page_number: cit.page_number,
                                              start_sec: cit.start_sec,
                                              source_url: cit.source_url,
                                              allowEdit: false,
                                            })
                                          }
                                          className="inline-flex items-center gap-1 rounded bg-indigo-50 px-2 py-0.5 text-[10px] font-semibold text-indigo-700 hover:bg-indigo-100"
                                        >
                                          <Eye className="h-3 w-3" />{" "}
                                          {cit.doc_format === "audio" || cit.doc_format === "video"
                                            ? "Play / Transcript"
                                            : cit.doc_format === "image" || cit.doc_format === "pdf"
                                            ? "View Page"
                                            : "Inspect"}
                                        </button>
                                      )}
                                    </div>
                                  </div>
                                  <p className="mt-1 line-clamp-3 text-[11px] text-slate-600">{cit.snippet}</p>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>

          <form onSubmit={handleAsk} className="flex gap-2 border-t border-slate-200 p-4">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a question from your study materials (e.g., What is CIA Triad?)..."
              className="flex-1 rounded-lg border border-slate-300 px-3.5 py-2 text-sm focus:border-indigo-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={asking || !question.trim()}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
            >
              {asking ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              {asking ? "Thinking..." : "Ask"}
            </button>
          </form>
        </div>
      </div>

      <CitationPreviewModal target={previewTarget} onClose={() => setPreviewTarget(null)} />
    </div>
  );
}
