import React, { useEffect, useRef, useState } from "react";
import { ExternalLink, FileText, Loader2, Play, Save, X } from "lucide-react";
import { api, ApiError } from "../api/client";
import type { DocumentExtractedTextResponse, EditedTextBlockInput } from "../types/api";

export interface CitationPreviewTarget {
  doc_id: string;
  source_filename: string;
  doc_format?: string;
  reference_label?: string;
  page_number?: number | null;
  start_sec?: number | null;
  source_url?: string | null;
  allowEdit?: boolean;
}

export default function CitationPreviewModal({
  target,
  onClose,
  onSavedReindex,
}: {
  target: CitationPreviewTarget | null;
  onClose: () => void;
  onSavedReindex?: () => void;
}) {
  const [data, setData] = useState<DocumentExtractedTextResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [pageNum, setPageNum] = useState(1);
  const [imgUrl, setImgUrl] = useState<string | null>(null);
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [editedBlocks, setEditedBlocks] = useState<EditedTextBlockInput[]>([]);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (!target) {
      setData(null);
      setImgUrl(null);
      setMediaUrl(null);
      setMsg(null);
      setErr(null);
      return;
    }
    let alive = true;
    setLoading(true);
    setErr(null);
    setMsg(null);
    setPageNum(Math.max(1, target.page_number ?? 1));

    api
      .getExtractedText(target.doc_id)
      .then((res) => {
        if (!alive) return;
        setData(res);
        setEditedBlocks(
          res.blocks.map((b) => ({
            page_number: b.page_number,
            ref_label: b.ref_label,
            section_title: b.section_title,
            start_sec: b.start_sec,
            end_sec: b.end_sec,
            source_modality: b.source_modality,
            ocr_confidence: b.ocr_confidence,
            text: b.text,
          }))
        );
        if (res.doc_format === "audio" || res.doc_format === "video") {
          void api
            .fetchProtectedBlobUrl(`/api/v1/documents/${encodeURIComponent(target.doc_id)}/media`)
            .then((u) => {
              if (alive) setMediaUrl(u);
            })
            .catch(() => {});
        }
      })
      .catch((e) => {
        if (alive) setErr(e instanceof ApiError ? e.message : "Could not load extracted content.");
      })
      .finally(() => {
        if (alive) setLoading(false);
      });

    return () => {
      alive = false;
    };
  }, [target]);

  useEffect(() => {
    if (!target || !data?.has_image_preview) {
      setImgUrl(null);
      return;
    }
    let alive = true;
    let objectUrl: string | null = null;
    api
      .fetchProtectedBlobUrl(`/api/v1/documents/${encodeURIComponent(target.doc_id)}/pages/${pageNum}/image`)
      .then((u) => {
        objectUrl = u;
        if (alive) setImgUrl(u);
        else URL.revokeObjectURL(u);
      })
      .catch(() => {
        if (alive) setImgUrl(null);
      });
    return () => {
      alive = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [target, data?.has_image_preview, pageNum]);

  useEffect(() => {
    return () => {
      if (mediaUrl) URL.revokeObjectURL(mediaUrl);
    };
  }, [mediaUrl]);

  if (!target) return null;

  const seekSeconds = Math.max(0, Math.floor(target.start_sec ?? 0));
  const ytHref =
    data?.source_url && target.start_sec != null
      ? `${data.source_url}${data.source_url.includes("?") ? "&" : "?"}t=${seekSeconds}s`
      : data?.source_url;

  const handleSaveReindex = async () => {
    if (!editedBlocks.length) return;
    setSaving(true);
    setErr(null);
    setMsg(null);
    try {
      const r = await api.updateExtractedText(target.doc_id, editedBlocks);
      setMsg(`Saved & safely reindexed (${r.indexed_chunks} chunks updated).`);
      onSavedReindex?.();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "Failed to save corrected text.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/60 p-4">
      <div className="flex max-h-[90vh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div className="min-w-0">
            <h3 className="truncate text-sm font-bold text-slate-900">
              {target.source_filename}
              {target.reference_label ? ` — ${target.reference_label}` : ""}
            </h3>
            {data && (
              <p className="mt-0.5 text-[11px] text-slate-500">
                Format: {data.doc_format.toUpperCase()}
                {data.ocr_used && data.ocr_avg_confidence != null
                  ? ` • OCR Confidence: ${data.ocr_avg_confidence.toFixed(1)}%`
                  : ""}
                {data.transcript_language ? ` • Lang: ${data.transcript_language}` : ""}
                {data.transcript_source ? ` • Source: ${data.transcript_source}` : ""}
              </p>
            )}
          </div>
          <div className="flex items-center gap-2">
            {ytHref && (
              <a
                href={ytHref}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-rose-700"
              >
                <ExternalLink className="h-3.5 w-3.5" /> Open YouTube @ {seekSeconds}s
              </a>
            )}
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100 hover:text-slate-900"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-5">
          {loading ? (
            <div className="flex h-48 items-center justify-center text-xs text-slate-500">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-indigo-600" /> Loading source preview...
            </div>
          ) : err ? (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-800">{err}</div>
          ) : (
            <div className="space-y-4">
              {msg && (
                <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs font-medium text-emerald-800">
                  {msg}
                </div>
              )}

              {/* Playable local audio/video jumped cleanly to cited timestamp */}
              {mediaUrl && data?.doc_format === "audio" && (
                <div className="rounded-xl border border-indigo-200 bg-indigo-50/50 p-3">
                  <p className="mb-1.5 flex items-center gap-1.5 text-xs font-semibold text-indigo-900">
                    <Play className="h-3.5 w-3.5" /> Lecture Audio Player {seekSeconds > 0 ? `(starting at ${seekSeconds}s)` : ""}
                  </p>
                  <audio
                    ref={audioRef}
                    controls
                    src={mediaUrl}
                    onLoadedMetadata={() => {
                      if (audioRef.current && seekSeconds > 0) audioRef.current.currentTime = seekSeconds;
                    }}
                    className="w-full"
                  />
                </div>
              )}

              {mediaUrl && data?.doc_format === "video" && (
                <div className="rounded-xl border border-indigo-200 bg-slate-950 p-3">
                  <video
                    ref={videoRef}
                    controls
                    src={mediaUrl}
                    onLoadedMetadata={() => {
                      if (videoRef.current && seekSeconds > 0) videoRef.current.currentTime = seekSeconds;
                    }}
                    className="max-h-72 w-full rounded-lg"
                  />
                </div>
              )}

              <div className={`grid gap-4 ${data?.has_image_preview ? "grid-cols-1 lg:grid-cols-2" : "grid-cols-1"}`}>
                {data?.has_image_preview && (
                  <div className="flex flex-col rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-700">
                      <span>Original Note / Page {pageNum} of {data.page_count}</span>
                      {data.page_count > 1 && (
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={pageNum <= 1}
                            onClick={() => setPageNum((p) => Math.max(1, p - 1))}
                            className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] disabled:opacity-40"
                          >
                            Prev
                          </button>
                          <button
                            type="button"
                            disabled={pageNum >= data.page_count}
                            onClick={() => setPageNum((p) => Math.min(data.page_count, p + 1))}
                            className="rounded border border-slate-300 bg-white px-2 py-0.5 text-[11px] disabled:opacity-40"
                          >
                            Next
                          </button>
                        </div>
                      )}
                    </div>
                    <div className="flex flex-1 items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-white">
                      {imgUrl ? (
                        <img src={imgUrl} alt={`Page ${pageNum}`} className="max-h-[460px] w-auto object-contain" />
                      ) : (
                        <span className="p-8 text-xs text-slate-400">Loading page image...</span>
                      )}
                    </div>
                  </div>
                )}

                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-700">
                      <FileText className="h-3.5 w-3.5 text-indigo-600" />
                      Extracted Text &amp; Confidence ({editedBlocks.length} block{editedBlocks.length === 1 ? "" : "s"})
                    </span>
                    {target.allowEdit !== false && (
                      <button
                        type="button"
                        disabled={saving || editedBlocks.length === 0}
                        onClick={() => void handleSaveReindex()}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                      >
                        {saving ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Save className="h-3.5 w-3.5" />}
                        Save &amp; Reindex
                      </button>
                    )}
                  </div>

                  <div className="max-h-[440px] space-y-2.5 overflow-y-auto pr-1">
                    {editedBlocks.map((blk, idx) => {
                      const lowConf = blk.ocr_confidence != null && blk.ocr_confidence < 60.0;
                      const origBlocks = Array.isArray((data?.media_meta as any)?.original_blocks)
                        ? ((data?.media_meta as any).original_blocks as any[])
                        : null;
                      const origMatch =
                        origBlocks &&
                        (origBlocks.find((ob) => ob.ref_label && ob.ref_label === blk.ref_label) ||
                          origBlocks[idx]);
                      return (
                        <div
                          key={idx}
                          className={`rounded-xl border p-3 ${
                            lowConf ? "border-amber-300 bg-amber-50/50" : "border-slate-200 bg-slate-50/50"
                          }`}
                        >
                          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
                            <span className="font-semibold text-indigo-700">
                              {blk.ref_label || `Block ${idx + 1}`}
                              {blk.source_modality ? ` • ${blk.source_modality.replace(/_/g, " ")}` : ""}
                            </span>
                            {blk.ocr_confidence != null && (
                              <span
                                className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                                  lowConf ? "bg-amber-200 text-amber-900" : "bg-emerald-100 text-emerald-800"
                                }`}
                              >
                                Conf: {blk.ocr_confidence.toFixed(1)}%{lowConf ? " (Review Recommended)" : ""}
                              </span>
                            )}
                          </div>
                          <textarea
                            rows={Math.min(8, Math.max(3, Math.ceil(blk.text.length / 80)))}
                            value={blk.text}
                            onChange={(e) => {
                              const v = e.target.value;
                              setEditedBlocks((prev) =>
                                prev.map((item, j) => (j === idx ? { ...item, text: v } : item))
                              );
                            }}
                            className="w-full rounded-lg border border-slate-300 bg-white p-2 font-mono text-xs leading-relaxed text-slate-800 focus:border-indigo-500 focus:outline-none"
                          />
                          {origMatch?.text && origMatch.text !== blk.text && (
                            <details className="mt-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-[11px] text-slate-600">
                              <summary className="cursor-pointer font-medium text-slate-700">
                                View original transcript ({origMatch.language || data?.transcript_language || "source"})
                              </summary>
                              <p className="mt-1 whitespace-pre-wrap leading-relaxed">{origMatch.text}</p>
                            </details>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
