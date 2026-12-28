#!/usr/bin/env python3
"""Generate docs/results.svg from results/two-stage-v0.3.0.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "two-stage-v0.3.0.json"
OUT_PATH = ROOT / "docs" / "results.svg"
FONT = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif"


def build_svg(data: dict) -> str:
    w, h = 960, 432
    aria = (
        "labelbank v0.3.0 two-stage retrieve and rerank benchmarks on banking77 (77 intents) "
        "and clinc150 (150 intents) using Qwen2.5-1.5B-Instruct: self-mined hard negatives add "
        "+8 to +9.5 pp Recall@1, and reverse-order debiased reranking pushes clinc150 to 93.5% "
        "Recall@1 and 0.9593 MAP@25."
    )
    subtitle = (
        "Measured on A100-80GB · 1,000 held-out test queries per bank · "
        "pool_size=10 · top-5 generative listwise reranker"
    )
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{aria}">',
        f'  <rect width="{w}" height="{h}" rx="14" fill="#f8fafc"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="13" '
        'fill="none" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <text x="26" y="36" font-family="{FONT}" font-size="19" font-weight="700" '
        'fill="#0f172a">labelbank v0.3.0 — Two-Stage Retrieve + Debiased Rerank '
        "(Qwen2.5-1.5B-Instruct)</text>",
        f'  <text x="26" y="58" font-family="{FONT}" font-size="13.5" '
        f'fill="#475569">{subtitle}</text>',
    ]

    panels = [
        (
            "banking77",
            "1. banking77 (77 Intents · 2k Train)",
            "+9.5 pp R@1 via 2-round self-mining",
            26,
            "#ccfbf1",
            "#0f766e",
        ),
        (
            "clinc150",
            "2. clinc150 (150 Intents · 3k Train)",
            "Debiased rerank: 93.5% R@1 · 0.9593 MAP",
            490,
            "#dbeafe",
            "#1d4ed8",
        ),
    ]
    arm_meta = [
        ("zero_shot", "Zero-shot backbone", "#94a3b8"),
        ("bootstrap_random", "Random negs (bootstrap)", "#64748b"),
        ("mined_round_1", "Self-mined R1", "#2563eb"),
        ("mined_round_2", "Self-mined R2", "#0284c7"),
        ("stage2_reranker", "Rerank top-5 (raw)", "#d97706"),
        ("stage2_reranker_debiased", "Rerank top-5 (debiased)", "#0f766e"),
    ]

    for ds_key, title, pill, x0, pill_bg, pill_fg in panels:
        arms = data["datasets"][ds_key]["arms"]
        lines.append(
            f'  <rect x="{x0}" y="76" width="444" height="330" rx="10" '
            'fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>'
        )
        lines.append(
            f'  <text x="{x0 + 18}" y="104" font-family="{FONT}" font-size="15" '
            f'font-weight="700" fill="#0f172a">{title}</text>'
        )
        lines.append(
            f'  <rect x="{x0 + 18}" y="115" width="348" height="24" rx="12" fill="{pill_bg}"/>'
        )
        lines.append(
            f'  <text x="{x0 + 192}" y="131" text-anchor="middle" font-family="{FONT}" '
            f'font-size="12.5" font-weight="700" fill="{pill_fg}">{pill}</text>'
        )

        bar_x = x0 + 180
        max_w = 152.0
        best_r1 = max(arms[k]["recall@1"] for k, _, _ in arm_meta)
        for idx, (akey, label, color) in enumerate(arm_meta):
            y = 158 + idx * 36
            r1 = arms[akey]["recall@1"]
            m25 = arms[akey]["map@25"]
            bw = max(4.0, r1 * max_w)
            is_best = r1 == best_r1
            weight = "700" if is_best else "500"
            lbl_fill = "#0f172a" if is_best else "#334155"
            val_fill = color if idx > 1 else "#475569"
            lines.append(
                f'  <text x="{x0 + 18}" y="{y + 14}" font-family="{FONT}" font-size="12" '
                f'font-weight="{weight}" fill="{lbl_fill}">{label}</text>'
            )
            lines.append(
                f'  <rect x="{bar_x}" y="{y + 1}" width="{bw:.1f}" height="18" rx="4" '
                f'fill="{color}"/>'
            )
            lines.append(
                f'  <text x="{bar_x + bw + 7:.1f}" y="{y + 14}" font-family="{FONT}" '
                f'font-size="12" font-weight="700" fill="{val_fill}">'
                f"{r1 * 100:.1f}% ({m25:.3f})</text>"
            )

        r5_pct = arms["mined_round_2"]["recall@5"] * 100
        lines.append(
            f'  <line x1="{x0 + 18}" y1="372" x2="{x0 + 426}" y2="372" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        lines.append(
            f'  <text x="{x0 + 18}" y="392" font-family="{FONT}" font-size="11.5" '
            f'fill="#64748b">Bars: Recall@1 (MAP@25 in parens) · R@5 reaches {r5_pct:.1f}%</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    OUT_PATH.write_text(build_svg(data), encoding="utf-8", newline="\n")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
