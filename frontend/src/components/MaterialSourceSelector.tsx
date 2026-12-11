import React, { useMemo, useState } from "react";
import { ChevronDown, FileText, Filter, Image as ImageIcon, Mic, X, Youtube } from "lucide-react";
import type { DocumentItem } from "../types/api";

function getSourceCategory(doc: DocumentItem): "youtube" | "handwritten" | "media" | "document" {
  const fmt = (doc.doc_format || "").toLowerCase();
  if (fmt === "youtube") return "youtube";
  if (fmt === "audio" || fmt === "video") return "media";
  if (fmt === "image" || doc.ocr_used) return "handwritten";
  return "document";
}

function CategoryIcon({ cat }: { cat: ReturnType<typeof getSourceCategory> }) {
  if (cat === "youtube") return <Youtube className="h-3.5 w-3.5 shrink-0 text-rose-600" />;
  if (cat === "handwritten") return <ImageIcon className="h-3.5 w-3.5 shrink-0 text-amber-600" />;
  if (cat === "media") return <Mic className="h-3.5 w-3.5 shrink-0 text-indigo-600" />;
  return <FileText className="h-3.5 w-3.5 shrink-0 text-slate-500" />;
}

export default function MaterialSourceSelector({
  documents,
  subjectId,
  selectedDocIds,
  onChange,
  compactLabel = "Source Scope",
}: {
  documents: DocumentItem[];
  subjectId?: string;
  selectedDocIds: string[];
  onChange: (ids: string[]) => void;
  compactLabel?: string;
}) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<"all" | "youtube" | "handwritten" | "document" | "media">("all");

  const readyDocs = useMemo(() => {
    return documents.filter((d) => {
      const okStatus = ["indexed", "completed", "approved"].includes((d.status || "").toLowerCase()) || d.chunk_count > 0;
      if (!okStatus) return false;
      if (subjectId && d.subject_id && d.subject_id !== subjectId) return false;
      return true;
    });
  }, [documents, subjectId]);

  const filteredDocs = useMemo(() => {
    if (tab === "all") return readyDocs;
    return readyDocs.filter((d) => getSourceCategory(d) === tab);
  }, [readyDocs, tab]);

  const toggleDoc = (id: string) => {
    if (selectedDocIds.includes(id)) {
      onChange(selectedDocIds.filter((x) => x !== id));
    } else {
      onChange([...selectedDocIds, id]);
    }
  };

  const selectOnlyCategory = (cat: ReturnType<typeof getSourceCategory>) => {
    const ids = readyDocs.filter((d) => getSourceCategory(d) === cat).map((d) => d.id);
    onChange(ids);
  };

  const summaryText =
    selectedDocIds.length === 0
      ? subjectId
        ? `All Subject Materials (${readyDocs.length})`
        : `All Uploaded Materials (${readyDocs.length})`
      : `${selectedDocIds.length} Specific Source${selectedDocIds.length === 1 ? "" : "s"} Selected`;

  return (
    <div className="relative">
      <div className="flex flex-wrap items-center gap-1.5">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
            selectedDocIds.length > 0
              ? "border-indigo-300 bg-indigo-50 text-indigo-800"
              : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
          }`}
        >
          <Filter className="h-3.5 w-3.5 shrink-0" />
          <span className="max-w-[230px] truncate">{compactLabel}: {summaryText}</span>
          <ChevronDown className="h-3.5 w-3.5 shrink-0 opacity-70" />
        </button>

        {selectedDocIds.length > 0 && (
          <button
            type="button"
            onClick={() => onChange([])}
            title="Clear specific source selection"
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-100 px-2 py-1 text-[11px] text-slate-600 hover:bg-slate-200"
          >
            <X className="h-3 w-3" /> Reset
          </button>
        )}
      </div>

      {open && (
        <div className="absolute left-0 top-full z-40 mt-1.5 w-[340px] max-w-[90vw] rounded-xl border border-slate-200 bg-white p-3 shadow-xl">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-bold text-slate-800">Restrict AI to Specific Sources</span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="mb-2 flex flex-wrap gap-1">
            {(
              [
                ["all", "All"],
                ["youtube", "YouTube"],
                ["handwritten", "Handwritten"],
                ["document", "Docs/PPT/PDF"],
                ["media", "Audio/Video"],
              ] as const
            ).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setTab(k)}
                className={`rounded-md px-2 py-1 text-[11px] font-medium ${
                  tab === k ? "bg-indigo-600 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="mb-2 flex flex-wrap gap-1 border-b border-slate-100 pb-2 text-[10px]">
            <button
              type="button"
              onClick={() => onChange([])}
              className="rounded bg-slate-100 px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-200"
            >
              Use All ({readyDocs.length})
            </button>
            {readyDocs.some((d) => getSourceCategory(d) === "youtube") && (
              <button
                type="button"
                onClick={() => selectOnlyCategory("youtube")}
                className="rounded bg-rose-50 px-2 py-0.5 font-medium text-rose-700 hover:bg-rose-100"
              >
                Only YouTube
              </button>
            )}
            {readyDocs.some((d) => getSourceCategory(d) === "handwritten") && (
              <button
                type="button"
                onClick={() => selectOnlyCategory("handwritten")}
                className="rounded bg-amber-50 px-2 py-0.5 font-medium text-amber-800 hover:bg-amber-100"
              >
                Only Handwritten
              </button>
            )}
            {readyDocs.some((d) => getSourceCategory(d) === "media") && (
              <button
                type="button"
                onClick={() => selectOnlyCategory("media")}
                className="rounded bg-indigo-50 px-2 py-0.5 font-medium text-indigo-700 hover:bg-indigo-100"
              >
                Only Audio/Video
              </button>
            )}
          </div>

          <div className="max-h-56 space-y-1 overflow-y-auto pr-1">
            {filteredDocs.length === 0 ? (
              <p className="py-4 text-center text-xs text-slate-400">No indexed materials match this filter.</p>
            ) : (
              filteredDocs.map((d) => {
                const cat = getSourceCategory(d);
                const checked = selectedDocIds.includes(d.id);
                return (
                  <label
                    key={d.id}
                    className={`flex cursor-pointer items-center gap-2 rounded-lg border px-2.5 py-1.5 text-xs ${
                      checked ? "border-indigo-300 bg-indigo-50/70" : "border-slate-100 hover:bg-slate-50"
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleDoc(d.id)}
                      className="rounded border-slate-300 text-indigo-600"
                    />
                    <CategoryIcon cat={cat} />
                    <span className="min-w-0 flex-1 truncate font-medium text-slate-800" title={d.original_filename}>
                      {d.original_filename}
                    </span>
                    <span className="shrink-0 text-[10px] text-slate-400">{d.chunk_count}c</span>
                  </label>
                );
              })
            )}
          </div>

          <div className="mt-2 flex items-center justify-between border-t border-slate-100 pt-2 text-[11px] text-slate-500">
            <span>{selectedDocIds.length === 0 ? "Searching all shown sources" : `${selectedDocIds.length} enforced on backend`}</span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="rounded-md bg-slate-900 px-2.5 py-1 font-semibold text-white hover:bg-slate-800"
            >
              Done
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
