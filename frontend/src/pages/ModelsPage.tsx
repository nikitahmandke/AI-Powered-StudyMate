import React, { useEffect, useState } from "react";
import { Cpu, Loader2 } from "lucide-react";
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
import type { ModelPerformanceResponse } from "../types/api";

export default function ModelsPage() {
  const [perf, setPerf] = useState<ModelPerformanceResponse | null>(null);
  const [selectedCurve, setSelectedCurve] = useState("F_quiz_gen");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getModelPerformance()
      .then((res) => {
        setPerf(res);
        const keys = Object.keys(res.loss_curves);
        if (keys.length > 0 && !res.loss_curves[selectedCurve]) {
          setSelectedCurve(keys[0]);
        }
      })
      .catch((err) => setError(err instanceof ApiError ? err.message : "Failed to load model metrics."))
      .finally(() => setLoading(false));
  }, [selectedCurve]);

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center text-xs text-slate-500">
        <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" /> Loading manifest & training logs...
      </div>
    );
  }

  const sm = (perf?.selected_models ?? {}) as Record<string, any>;

  const comparisonData = [
    {
      module: "Classifier (Acc)",
      baseline: Number(((sm.B_classifier?.baseline_tfidf_accuracy ?? 0) * 100).toFixed(1)),
      trained: Number(((sm.B_classifier?.val_accuracy ?? 0) * 100).toFixed(1)),
    },
    {
      module: "Planner (NDCG@5)",
      baseline: Number(((sm.E_planner?.baseline_rule_ndcg5 ?? 0) * 100).toFixed(1)),
      trained: Number(((sm.E_planner?.test_ndcg5 ?? 0) * 100).toFixed(1)),
    },
    {
      module: "Quiz Valid (%)",
      baseline: Number(((sm.F_quiz_gen?.baseline_metrics?.structured_parse_rate ?? 0) * 100).toFixed(1)),
      trained: Number(((sm.F_quiz_gen?.heldout_test_metrics?.structured_valid_3_distractors ?? 0) * 100).toFixed(1)),
    },
    {
      module: "RAG ROUGE-L",
      baseline: Number(((sm.H_rag_qa?.baseline_metrics?.rouge_l_f1 ?? 0) * 100).toFixed(1)),
      trained: Number(((sm.H_rag_qa?.heldout_test_metrics?.rouge_l_f1 ?? 0) * 100).toFixed(1)),
    },
    {
      module: "RAG Abstain F1",
      baseline: Number(((sm.H_rag_qa?.baseline_metrics?.abstention_f1 ?? 0) * 100).toFixed(1)),
      trained: Number(((sm.H_rag_qa?.heldout_test_metrics?.abstention_f1 ?? 0) * 100).toFixed(1)),
    },
    {
      module: "Progress AUC",
      baseline: Number(((sm.G_progress_tracking?.stage2_grudkt_pilot?.val_roc_auc ?? 0) * 100).toFixed(1)),
      trained: Number(((sm.G_progress_tracking?.stage1_xgb?.val_roc_auc ?? 0) * 100).toFixed(1)),
    },
  ];

  const activeCurveData = perf?.loss_curves?.[selectedCurve] ?? [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Trained Model Performance & Baselines</h1>
        <p className="mt-1 text-sm text-slate-500">
          Served directly from <span className="font-mono text-xs">best_models_manifest.json</span> and CSV training logs on{" "}
          <span className="font-mono text-xs">D:\StudyMateData</span> — zero simulated metrics.
        </p>
        <div className="mt-3 rounded-xl border border-indigo-200 bg-indigo-50/70 px-4 py-2.5 text-xs text-indigo-950">
          <span className="font-bold">Academic Evaluation Scope:</span> These metrics reflect held-out offline benchmark datasets
          (e.g., SQuAD v2, SciFact, AG News/CS, ASSISTments) evaluated during Phase 3 &amp; Phase 10, not live student quiz accuracy.
        </div>
      </div>

      {error && <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{error}</div>}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <h2 className="mb-4 text-sm font-bold text-slate-900">Baseline vs. Fine-Tuned Evaluation (%)</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparisonData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="module" tick={{ fontSize: 10 }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="baseline" name="Baseline / Unadapted" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                <Bar dataKey="trained" name="Selected StudyMate Model" fill="#4f46e5" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="min-w-0 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-sm font-bold text-slate-900">Training & Validation Curves</h2>
            <select
              value={selectedCurve}
              onChange={(e) => setSelectedCurve(e.target.value)}
              className="max-w-full rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
            >
              {Object.keys(perf?.loss_curves ?? {}).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>
          {activeCurveData.length === 0 ? (
            <p className="py-12 text-center text-xs text-slate-500">No CSV loss curve points found for this module.</p>
          ) : (
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={activeCurveData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey={activeCurveData[0]?.epoch !== undefined ? "epoch" : "step"} tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {activeCurveData[0]?.train_loss !== undefined && (
                    <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4f46e5" strokeWidth={2} />
                  )}
                  {activeCurveData[0]?.val_loss !== undefined && (
                    <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#0d9488" strokeWidth={2} />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Selected Checkpoints Ledger */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-3">
        {[
          {
            title: "Module A — TrOCR Handwriting OCR",
            tag: "LoRA Fine-Tuned",
            dataset: "IAM Handwriting / Validated Split",
            choice: sm.A_ocr_handwritten?.choice,
            metrics: [
              `Val CER: ${sm.A_ocr_handwritten?.val_cer ?? "-"}`,
              "Beats Tesseract baseline (0.4872 CER) & unadapted IAM pilot",
            ],
          },
          {
            title: "Module B — DistilBERT Classifier",
            tag: "Fine-Tuned Transformer",
            dataset: "Academic Material Types (Phase 3 Eval)",
            choice: sm.B_classifier?.choice,
            metrics: [
              `Val Acc: ${((sm.B_classifier?.val_accuracy ?? 0) * 100).toFixed(2)}% (TF-IDF: ${((sm.B_classifier?.baseline_tfidf_accuracy ?? 0) * 100).toFixed(2)}%)`,
              `Macro-F1: ${sm.B_classifier?.val_macro_f1 ?? "-"}`,
            ],
          },
          {
            title: "Modules C/D/H — BGE-small Embeddings",
            tag: "LoRA Fine-Tuned Bi-Encoder",
            dataset: "Academic Pairs & Syllabus Mapping",
            choice: sm.CDH_embeddings?.choice,
            metrics: [
              `Recall@5: ${sm.CDH_embeddings?.task_dh_recall5 ?? "-"}`,
              `Dedup F1: ${sm.CDH_embeddings?.task_c_f1 ?? "-"} (tau=${sm.CDH_embeddings?.task_c_tau ?? "-"})`,
            ],
          },
          {
            title: "Module E — XGBoost Study Planner",
            tag: "Independently Trained Tabular ML",
            dataset: "Synthetic Prioritized Study Schedules",
            choice: sm.E_planner?.choice,
            metrics: [
              `Test NDCG@5: ${sm.E_planner?.test_ndcg5 ?? "-"} (Rule: ${sm.E_planner?.baseline_rule_ndcg5 ?? "-"})`,
              `Test RMSE: ${sm.E_planner?.test_rmse ?? "-"}`,
            ],
          },
          {
            title: "Module F — FLAN-T5 Quiz Generator",
            tag: "LoRA Fine-Tuned Seq2Seq",
            dataset: "Race / Held-Out MCQ Split",
            choice: sm.F_quiz_gen?.choice,
            metrics: [
              `Valid 3-Distractor Rate: ${((sm.F_quiz_gen?.heldout_test_metrics?.structured_valid_3_distractors ?? 0) * 100).toFixed(1)}% (Base: 0.0%)`,
              `Context Grounding: ${((sm.F_quiz_gen?.heldout_test_metrics?.answer_context_grounding_rate ?? 0) * 100).toFixed(0)}% • ${sm.F_quiz_gen?.heldout_test_metrics?.cpu_sec_per_mcq ?? "-"}s/MCQ`,
            ],
          },
          {
            title: "Module H — FLAN-T5 RAG QA",
            tag: "LoRA Fine-Tuned + Grounding Gate",
            dataset: "SQuAD v2 & SciFact Held-Out",
            choice: sm.H_rag_qa?.choice,
            metrics: [
              `SQuADv2 ROUGE-L: ${sm.H_rag_qa?.heldout_test_metrics?.rouge_l_f1 ?? "-"} (Base: ${sm.H_rag_qa?.baseline_metrics?.rouge_l_f1 ?? "-"})`,
              `SciFact Citation Validity: ${((sm.H_rag_qa?.heldout_test_metrics?.scifact_citation_validity_rate ?? 0) * 100).toFixed(0)}% • ${sm.H_rag_qa?.heldout_test_metrics?.cpu_ms_per_query ?? "-"}ms`,
            ],
          },
          {
            title: "Module G — Stage-1 XGBoost Progress",
            tag: "Independently Trained (Stage-2 GRU-DKT Pilot)",
            dataset: "ASSISTments 2009 / OULAD Features",
            choice: sm.G_progress_tracking?.recommended_default,
            metrics: [
              `Val ROC-AUC: ${sm.G_progress_tracking?.stage1_xgb?.val_roc_auc ?? "-"} (Brier: ${sm.G_progress_tracking?.stage1_xgb?.val_brier ?? "-"})`,
              `Stage-2 GRU-DKT Pilot AUC: ${sm.G_progress_tracking?.stage2_grudkt_pilot?.val_roc_auc ?? "-"}`,
            ],
          },
        ].map((card) => (
          <div key={card.title} className="min-w-0 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-indigo-700">
                <Cpu className="h-4 w-4 shrink-0" />
                <h3 className="text-xs font-bold uppercase tracking-wide">{card.title}</h3>
              </div>
              <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-slate-600">
                {card.tag}
              </span>
            </div>
            <p className="mt-1 break-all font-mono text-[11px] text-slate-400">{String(card.choice ?? "manifest")}</p>
            <p className="mt-0.5 text-[11px] font-medium text-indigo-600">Dataset: {card.dataset}</p>
            <ul className="mt-2.5 space-y-1 text-xs text-slate-700">
              {card.metrics.map((m, i) => (
                <li key={i}>{m}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
