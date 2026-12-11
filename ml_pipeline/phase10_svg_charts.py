"""Pure-Python publication-ready vector SVG chart generators for Phase 10 benchmark report."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any


def _esc(txt: Any) -> str:
    return html.escape(str(txt), quote=True)


def write_grouped_bar_svg(
    path: Path,
    title: str,
    subtitle: str,
    groups: list[dict[str, Any]],
    series_names: list[str],
    colors: list[str],
    y_label: str = "Score (%)",
) -> None:
    """Render grouped vertical bar chart comparing Baseline vs Pretrained vs Fine-Tuned."""
    w, h = 880, 400
    pad_l, pad_r, pad_t, pad_b = 70, 30, 70, 95
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    n_g = max(1, len(groups))
    n_s = max(1, len(series_names))
    gw = plot_w / n_g
    bw = min(28.0, (gw * 0.72) / n_s)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="{pad_l}" y="28" font-size="16" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
        f'<text x="{pad_l}" y="47" font-size="11.5" fill="#475569">{_esc(subtitle)}</text>',
    ]

    # Grid & Y axis (0..100)
    for tick in (0, 20, 40, 60, 80, 100):
        y = pad_t + plot_h * (1.0 - tick / 100.0)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="10.5" text-anchor="end" fill="#64748b">{tick}</text>')

    parts.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#64748b" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#64748b" stroke-width="1.2"/>')
    parts.append(f'<text x="18" y="{pad_t + plot_h / 2}" font-size="11" font-weight="600" fill="#334155" transform="rotate(-90 18 {pad_t + plot_h / 2})">{_esc(y_label)}</text>')

    # Bars
    for gi, grp in enumerate(groups):
        gx = pad_l + gi * gw + (gw - bw * n_s - 4 * (n_s - 1)) / 2.0
        vals = grp["values"]
        for si, v in enumerate(vals):
            if v is None:
                continue
            val = max(0.0, min(100.0, float(v)))
            bh = plot_h * (val / 100.0)
            bx = gx + si * (bw + 4)
            by = pad_t + plot_h - bh
            col = colors[si % len(colors)]
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            parts.append(
                f'<text x="{bx + bw / 2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" font-size="9.5" font-weight="600" text-anchor="middle" fill="#1e293b">{val:.1f}</text>'
            )
        cx = pad_l + gi * gw + gw / 2.0
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 18}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#1e293b">{_esc(grp["label"])}</text>'
        )
        if grp.get("sub"):
            parts.append(
                f'<text x="{cx:.1f}" y="{pad_t + plot_h + 33}" font-size="9.5" text-anchor="middle" fill="#64748b">{_esc(grp["sub"])}</text>'
            )

    # Legend
    lx = pad_l
    ly = h - 22
    for si, sname in enumerate(series_names):
        col = colors[si % len(colors)]
        parts.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{lx + 17}" y="{ly}" font-size="11" font-weight="600" fill="#334155">{_esc(sname)}</text>')
        lx += 200

    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_confusion_matrix_svg(
    path: Path,
    title: str,
    labels: list[str],
    matrix: list[list[int]],
) -> None:
    """Render a publication-ready heatmap confusion matrix SVG."""
    n = len(labels)
    compact = n > 8
    cell = 50 if compact else 88
    pad_l, pad_t, pad_r, pad_b = (150 if compact else 155), 72, 30, (115 if compact else 65)
    w = pad_l + n * cell + pad_r
    h = pad_t + n * cell + pad_b
    max_v = max(1, max(v for row in matrix for v in row))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="20" y="28" font-size="15" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
        '<text x="20" y="46" font-size="11" fill="#475569">Rows = Ground Truth | Columns = Predicted Class (Held-out Test N=649)</text>',
    ]

    for r in range(n):
        row_sum = max(1, sum(matrix[r]))
        parts.append(
            f'<text x="{pad_l - 8}" y="{pad_t + r * cell + cell / 2 + 4:.1f}" font-size="{10 if compact else 11}" font-weight="600" text-anchor="end" fill="#1e293b">{_esc(labels[r])}</text>'
        )
        for c in range(n):
            v = matrix[r][c]
            pct = (v / row_sum) * 100.0
            intensity = v / max_v
            r_col = int(241 - intensity * 175)
            g_col = int(245 - intensity * 170)
            b_col = int(249 - intensity * 35)
            fill = f"rgb({r_col},{g_col},{b_col})"
            txt_col = "#ffffff" if intensity > 0.55 else "#0f172a"
            x = pad_l + c * cell
            y = pad_t + r * cell
            parts.append(f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" fill="{fill}" stroke="#cbd5e1" rx="3"/>')
            parts.append(f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 - (1 if compact else 2):.1f}" font-size="{11 if compact else 14}" font-weight="700" text-anchor="middle" fill="{txt_col}">{v}</text>')
            parts.append(f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2 + (11 if compact else 15):.1f}" font-size="{8 if compact else 10}" text-anchor="middle" fill="{txt_col}">{pct:.0f}%</text>')

    for c in range(n):
        cx = pad_l + c * cell + cell / 2
        cy = pad_t + n * cell + 14
        if compact:
            parts.append(
                f'<text x="{cx:.1f}" y="{cy:.1f}" font-size="9.5" font-weight="600" text-anchor="end" fill="#1e293b" transform="rotate(-40 {cx:.1f} {cy:.1f})">{_esc(labels[c])}</text>'
            )
        else:
            parts.append(
                f'<text x="{cx:.1f}" y="{cy + 8:.1f}" font-size="10.5" font-weight="600" text-anchor="middle" fill="#1e293b">{_esc(labels[c])}</text>'
            )

    parts.append(
        f'<text x="{pad_l + (n * cell) / 2:.1f}" y="{h - 12}" font-size="11.5" font-weight="700" text-anchor="middle" fill="#334155">Predicted Subject / Material Class</text>'
    )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_horizontal_bars_svg(
    path: Path,
    title: str,
    subtitle: str,
    items: list[dict[str, Any]],
    value_key: str,
    unit: str,
    color: str = "#0284c7",
) -> None:
    """Render clean horizontal bar chart for latency or RSS memory profiles."""
    w = 780
    row_h = 38
    pad_l, pad_r, pad_t, pad_b = 240, 75, 68, 30
    h = pad_t + len(items) * row_h + pad_b
    plot_w = w - pad_l - pad_r
    max_v = max(1e-6, max(float(it[value_key]) for it in items))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="20" y="28" font-size="15" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
        f'<text x="20" y="47" font-size="11" fill="#475569">{_esc(subtitle)}</text>',
    ]

    for idx, it in enumerate(items):
        y = pad_t + idx * row_h
        val = float(it[value_key])
        bw = (val / max_v) * plot_w
        parts.append(
            f'<text x="{pad_l - 10}" y="{y + 18}" font-size="11" font-weight="600" text-anchor="end" fill="#1e293b">{_esc(it["label"])}</text>'
        )
        parts.append(f'<rect x="{pad_l}" y="{y + 4}" width="{plot_w}" height="20" fill="#f1f5f9" rx="4"/>')
        parts.append(f'<rect x="{pad_l}" y="{y + 4}" width="{max(3.0, bw):.1f}" height="20" fill="{color}" rx="4"/>')
        parts.append(
            f'<text x="{pad_l + bw + 8:.1f}" y="{y + 18}" font-size="11" font-weight="600" fill="#0f172a">{val:.1f} {_esc(unit)}</text>'
        )

    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def write_multi_loss_svg(path: Path, curves: dict[str, list[dict[str, float]]]) -> None:
    """Render a 2x2 grid of training/validation loss curves from CSV logs."""
    keys = list(curves.keys())[:4]
    cw, ch = 390, 220
    w = 820
    h = 60 + ((len(keys) + 1) // 2) * (ch + 20)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        '<text x="24" y="28" font-size="16" font-weight="700" fill="#0f172a">Fine-Tuned Model Training & Validation Loss Curves</text>',
        '<text x="24" y="46" font-size="11" fill="#475569">Indigo = Train Loss | Teal = Validation Loss (from D:\\StudyMateData\\logs CSVs)</text>',
    ]

    for idx, name in enumerate(keys):
        col = idx % 2
        row = idx // 2
        ox = 20 + col * (cw + 10)
        oy = 62 + row * (ch + 15)
        pts = curves[name]

        parts.append(f'<rect x="{ox}" y="{oy}" width="{cw}" height="{ch}" fill="#f8fafc" stroke="#e2e8f0" rx="6"/>')
        parts.append(f'<text x="{ox + 14}" y="{oy + 22}" font-size="12" font-weight="700" fill="#1e293b">{_esc(name)}</text>')

        t_pts = [(float(r.get("step", i + 1)), float(r["train_loss"])) for i, r in enumerate(pts) if r.get("train_loss") is not None]
        v_pts = [(float(r.get("step", i + 1)), float(r["val_loss"])) for i, r in enumerate(pts) if r.get("val_loss") is not None]
        all_p = t_pts + v_pts
        if not all_p:
            continue

        xs = [p[0] for p in all_p]
        ys = [p[1] for p in all_p]
        x0, x1 = min(xs), max(xs) if max(xs) > min(xs) else min(xs) + 1.0
        y0, y1 = min(ys) * 0.9, max(ys) * 1.05 if max(ys) > 0 else 1.0
        pl, pr, pt, pb = ox + 45, ox + cw - 15, oy + 36, oy + ch - 28

        def _xy(px: float, py: float) -> str:
            sx = pl + ((px - x0) / (x1 - x0)) * (pr - pl)
            sy = pb - ((py - y0) / (y1 - y0)) * (pb - pt)
            return f"{sx:.1f},{sy:.1f}"

        parts.append(f'<line x1="{pl}" y1="{pb}" x2="{pr}" y2="{pb}" stroke="#94a3b8"/>')
        parts.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pb}" stroke="#94a3b8"/>')
        parts.append(f'<text x="{pl - 5}" y="{pt + 6}" font-size="9.5" text-anchor="end" fill="#64748b">{y1:.2f}</text>')
        parts.append(f'<text x="{pl - 5}" y="{pb}" font-size="9.5" text-anchor="end" fill="#64748b">{y0:.2f}</text>')

        if len(t_pts) >= 2:
            poly = " ".join(_xy(px, py) for px, py in t_pts)
            parts.append(f'<polyline fill="none" stroke="#4f46e5" stroke-width="2.2" points="{poly}"/>')
        if len(v_pts) >= 2:
            poly = " ".join(_xy(px, py) for px, py in v_pts)
            parts.append(f'<polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{poly}"/>')

    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
