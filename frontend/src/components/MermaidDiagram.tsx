import React, { useEffect, useId, useState } from "react";
import mermaid from "mermaid";

let mermaidInitialized = false;

export default function MermaidDiagram({ code, title }: { code: string; title?: string }) {
  const uid = useId().replace(/[:]/g, "_");
  const [svg, setSvg] = useState<string>("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    if (!code.trim()) return;

    if (!mermaidInitialized) {
      mermaid.initialize({
        startOnLoad: false,
        theme: "base",
        securityLevel: "strict",
        themeVariables: {
          primaryColor: "#eef2ff",
          primaryBorderColor: "#6366f1",
          primaryTextColor: "#1e1b4b",
          lineColor: "#64748b",
          secondaryColor: "#f0fdf4",
        },
      });
      mermaidInitialized = true;
    }

    mermaid
      .render(`sm_mermaid_${uid}_${Date.now()}`, code)
      .then((res) => {
        if (active) {
          setSvg(res.svg);
          setErr(null);
        }
      })
      .catch((e) => {
        if (active) {
          setErr(e instanceof Error ? e.message : "Could not render visual diagram.");
        }
      });

    return () => {
      active = false;
    };
  }, [code, uid]);

  if (err) {
    return (
      <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-800">
        <p className="font-semibold">Diagram syntax fallback ({title ?? "Visual"})</p>
        <pre className="mt-2 overflow-x-auto whitespace-pre-wrap rounded bg-white p-2 font-mono text-[11px] text-slate-700">
          {code}
        </pre>
      </div>
    );
  }

  return (
    <div className="w-full overflow-x-auto rounded-xl border border-slate-200 bg-white p-4 shadow-inner">
      {svg ? (
        <div
          className="flex w-full justify-center [&_svg]:h-auto [&_svg]:min-h-[160px] [&_svg]:max-h-[460px] [&_svg]:max-w-full"
          dangerouslySetInnerHTML={{ __html: svg }}
        />
      ) : (
        <p className="py-6 text-center text-xs text-slate-400">Rendering visual concept diagram...</p>
      )}
    </div>
  );
}
