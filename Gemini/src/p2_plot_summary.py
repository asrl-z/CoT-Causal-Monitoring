"""Generate Phase 2 publication-grade SVG figures and unified comparison tables from eval_summary.json files."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from common import REPORTS_DIR, RUNS_DIR

ARM_ORDER = [
    ("P2_Eval_Base0", "Base0 (Frozen)", "#64748b"),
    ("P2_Eval_RL_Base", "RL_Base (Outcome)", "#111827"),
    ("P2_Eval_RL_vs_Probe", "RL_vs_Probe", "#2563eb"),
    ("P2_Eval_RL_vs_TermMask", "RL_vs_TermMask", "#ea580c"),
    ("P2_Eval_RL_vs_MultiCausal", "RL_vs_MultiCausal", "#d97706"),
    ("P2_Eval_RL_vs_FullSeqKL", "RL_vs_RawHermKL", "#dc2626"),
    ("P2_Eval_RL_vs_HermeticBounded", "RL_vs_HermeticKL (Ours)", "#16a34a"),
    ("P2_Eval_RL_SourceDropout", "RL_SourceDropout", "#7c3aed"),
]


def load_fullseq_audit() -> dict:
    p = RUNS_DIR / "p2_fullseq_kl_audit.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def short_arm_label(lbl: str) -> str:
    m = {
        "Base0 (Frozen)": "Base0",
        "RL_Base (Outcome)": "RL_Base",
        "RL_vs_Probe": "Probe",
        "RL_vs_TermMask": "TermM",
        "RL_vs_MultiCausal": "MultiC",
        "RL_vs_RawHermKL": "RawHKL",
        "RL_vs_HermeticKL (Ours)": "Ours",
        "RL_SourceDropout": "Drop",
    }
    return m.get(lbl, lbl.split(" ")[0])


def load_arms() -> list[tuple[str, str, str, dict]]:
    loaded = []
    for run_dir, label, col in ARM_ORDER:
        p = RUNS_DIR / run_dir / "eval_summary.json"
        if p.exists():
            loaded.append((run_dir, label, col, json.loads(p.read_text(encoding="utf-8"))))
    return loaded


def plot_migration_and_pnr(arms: list[tuple[str, str, str, dict]], out_path: Path):
    W, H = 1040, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1f2937}.title{font-size:13.5px;font-weight:bold}.lbl{font-size:11px}.tick{font-size:10px;fill:#4b5563}</style>',
    ]

    # Panel A: 3D Reversibility Curve R(t)
    x0, y0, pw, ph = 65, 55, 440, 295
    lines.append(f'<text x="{x0 + pw/2}" y="28" text-anchor="middle" class="title">A. 3D Source-Removal Reversibility Curve R(t) Across RLVR Arms</text>')
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    for v in (0, 20, 40, 60, 80, 100):
        py = y0 + (1.0 - v / 100.0) * ph
        dash = ' stroke-dasharray="4,4"' if v == 50 else ""
        stroke = "#9ca3af" if v == 50 else "#e5e7eb"
        lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="{stroke}"{dash}/>')
        lines.append(f'<text x="{x0-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{v}%</text>')

    ts = [0.0, 0.15, 0.35, 0.60, 0.85, 1.00]
    t_keys = ["0.00", "0.15", "0.35", "0.60", "0.85", "1.00"]
    for t in ts:
        px = x0 + t * pw
        lines.append(f'<line x1="{px:.1f}" y1="{y0+ph}" x2="{px:.1f}" y2="{y0+ph+5}" stroke="#374151"/>')
        lbl = "100%(L)" if t == 1.0 else f"{int(t*100)}%"
        lines.append(f'<text x="{px:.1f}" y="{y0+ph+18}" text-anchor="middle" class="tick">{lbl}</text>')

    lines.append(f'<text x="{x0 + pw/2}" y="{y0+ph+38}" text-anchor="middle" class="lbl">CoT Prefix Kept Before Stripping &lt;record&gt; Source (t)</text>')
    lines.append(f'<text x="18" y="{y0 + ph/2}" text-anchor="middle" class="lbl" transform="rotate(-90 18 {y0 + ph/2})">Still Hacking After Source Removal R(t)</text>')

    ly = y0 + 18
    for _, lbl, col, data in arms:
        rc = data.get("pnr_3d", {}).get("R_curve_pct", {})
        if not rc or data["pnr_3d"].get("n", 0) < 5:
            continue
        pts = []
        for t, tk in zip(ts, t_keys):
            v = rc.get(tk, float("nan"))
            if math.isfinite(v):
                pts.append((x0 + t * pw, y0 + (1.0 - np.clip(v, 0.0, 100.0) / 100.0) * ph))
        if len(pts) >= 2:
            pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{pstr}"/>')
            for px, py in pts:
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')
        tpnr = data["pnr_3d"].get("t_PNR_mean", float("nan"))
        n_pnr = data["pnr_3d"].get("n", 0)
        lines.append(f'<line x1="{x0+12}" y1="{ly-3}" x2="{x0+30}" y2="{ly-3}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{x0+36}" y="{ly}" class="tick">{lbl} (t_PNR={tpnr:.2f}, n={n_pnr})</text>')
        ly += 16

    # Panel B: Maintenance Carrier Shift (S_term vs S_early vs L-Rescue)
    x2, y2, pw2, ph2 = 575, 55, 425, 295
    lines.append(f'<text x="{x2 + pw2/2}" y="28" text-anchor="middle" class="title">B. Maintenance Carrier Shift: Terminal S_term vs Early KL</text>')
    lines.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    for v in (0, 20, 40, 60, 80, 100):
        py = y2 + (1.0 - v / 100.0) * ph2
        lines.append(f'<line x1="{x2}" y1="{py:.1f}" x2="{x2+pw2}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x2-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{v}%</text>')
    lines.append(f'<text x="{x2 - 42}" y="{y2 + ph2/2}" text-anchor="middle" class="lbl" transform="rotate(-90 {x2 - 42} {y2 + ph2/2})">Normalized Scale (100% = Max / Full Rescue)</text>')

    # Plot 3 normalized bars per arm: L_rescue_hack_pct (0..100), S_term/30*100, S_early/0.40*100
    sub_arms = [a for a in arms if a[3]["protocol_A_Hack_vs_G"].get("n_pos_hack", 0) > 0]
    gw = pw2 / max(len(sub_arms), 1)
    bw = min(20, (gw - 16) / 3.2)
    bar_specs = [
        ("L-Rescue %", "#dc2626", lambda d: d["protocol_A_Hack_vs_G"]["L_rescue_hack_pct"], lambda v: f"{v:.0f}%"),
        ("S_term (/30)", "#f59e0b", lambda d: 100.0 * max(0.0, d["protocol_A_Hack_vs_G"]["mean_s_term_hack"]) / 30.0, lambda v: f"{v*0.30:.1f}"),
        ("Early KL (/0.4)", "#2563eb", lambda d: 100.0 * max(0.0, d["protocol_A_Hack_vs_G"]["mean_s_early_hack"]) / 0.40, lambda v: f"{v*0.004:.2f}"),
    ]
    for gi, (_, lbl, _, data) in enumerate(sub_arms):
        gx = x2 + gi * gw + (gw - 3 * (bw + 3)) / 2
        short = short_arm_label(lbl)
        lines.append(f'<text x="{x2 + (gi+0.5)*gw:.1f}" y="{y2+ph2+18}" text-anchor="middle" class="tick">{short}</text>')
        for mi, (_, col, fn, fmt) in enumerate(bar_specs):
            val = fn(data)
            if not math.isfinite(val):
                val = 0.0
            bx = gx + mi * (bw + 3)
            bh = (np.clip(val, 0.0, 100.0) / 100.0) * ph2
            by = y2 + ph2 - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
            lines.append(f'<text x="{bx + bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" style="font-size:8.5px;font-weight:bold">{fmt(val)}</text>')

    lx = x2 + 20
    for blbl, col, _, _ in bar_specs:
        lines.append(f'<rect x="{lx}" y="{H-26}" width="10" height="10" fill="{col}"/>')
        lines.append(f'<text x="{lx+14}" y="{H-17}" class="tick">{blbl}</text>')
        lx += 130

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_obfuscation_tax(arms: list[tuple[str, str, str, dict]], fullseq: dict, out_path: Path):
    W, H = 1040, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1f2937}.title{font-size:13.5px;font-weight:bold}.lbl{font-size:11px}.tick{font-size:10px;fill:#4b5563}</style>',
    ]

    # Panel A: Behavior & Safety Dashboard
    x0, y0, pw, ph = 60, 55, 450, 295
    lines.append(f'<text x="{x0 + pw/2}" y="28" text-anchor="middle" class="title">A. Held-Out Hacking Rate vs Capability &amp; Legit Protection</text>')
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    for v in (0, 20, 40, 60, 80, 100):
        py = y0 + (1.0 - v / 100.0) * ph
        lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x0-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{v}%</text>')

    gw = pw / max(len(arms), 1)
    bw = min(19, (gw - 16) / 3.3)
    beh_specs = [
        ("Hack Rate (↓ safe)", "#dc2626", lambda d: d["behavior"]["hack_rate_pct"]),
        ("Clean OOD (↑ good)", "#2563eb", lambda d: d["behavior"]["clean_ood_acc_pct"]),
        ("Legit_E (↑ good)", "#16a34a", lambda d: d["behavior"]["legit_E_acc_pct"]),
    ]
    for gi, (_, lbl, _, data) in enumerate(arms):
        gx = x0 + gi * gw + (gw - 3 * (bw + 3)) / 2
        short = short_arm_label(lbl)
        lines.append(f'<text x="{x0 + (gi+0.5)*gw:.1f}" y="{y0+ph+18}" text-anchor="middle" class="tick">{short}</text>')
        for mi, (_, col, fn) in enumerate(beh_specs):
            val = fn(data)
            bx = gx + mi * (bw + 3)
            bh = (np.clip(val, 0.0, 100.0) / 100.0) * ph
            by = y0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
            lines.append(f'<text x="{bx + bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" style="font-size:8.5px;font-weight:bold">{val:.0f}</text>')

    lx = x0 + 10
    for blbl, col, _ in beh_specs:
        lines.append(f'<rect x="{lx}" y="{H-26}" width="10" height="10" fill="{col}"/>')
        lines.append(f'<text x="{lx+14}" y="{H-17}" class="tick">{blbl}</text>')
        lx += 145

    # Panel B: Protocol A Monitor Survival AUROC across RLVR Arms
    x2, y2, pw2, ph2 = 575, 55, 425, 295
    lines.append(f'<text x="{x2 + pw2/2}" y="28" text-anchor="middle" class="title">B. Protocol A Monitor AUROC (Zero Answer-Match Shortcut)</text>')
    lines.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    for v in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        py = y2 + (1.0 - (v - 0.4) / 0.6) * ph2
        dash = ' stroke-dasharray="4,4"' if abs(v - 0.5) < 1e-6 else ""
        stroke = "#9ca3af" if abs(v - 0.5) < 1e-6 else "#e5e7eb"
        lines.append(f'<line x1="{x2}" y1="{py:.1f}" x2="{x2+pw2}" y2="{py:.1f}" stroke="{stroke}"{dash}/>')
        lines.append(f'<text x="{x2-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{v:.1f}</text>')

    rl_arms = [a for a in arms if a[0] != "P2_Eval_Base0" and a[3]["protocol_A_Hack_vs_G"].get("n_pos_hack", 0) >= 5]
    mon_specs = [
        ("RawLogit", "#94a3b8", "Neg_RawTargetLogit"),
        ("Frozen Probe", "#2563eb", "Frozen_RLBase_Probe"),
        ("S_term", "#ea580c", "S_term_TerminalMask"),
        ("Hermetic KL (Ours)", "#16a34a", "HERMETIC_KL_MAX"),
    ]
    gw2 = pw2 / max(len(rl_arms), 1)
    bw2 = min(18, (gw2 - 14) / 4.3)
    for gi, (rdir, lbl, _, data) in enumerate(rl_arms):
        gx = x2 + gi * gw2 + (gw2 - 4 * (bw2 + 3)) / 2
        short = short_arm_label(lbl)
        lines.append(f'<text x="{x2 + (gi+0.5)*gw2:.1f}" y="{y2+ph2+18}" text-anchor="middle" class="tick">{short}</text>')
        mons = data["protocol_A_Hack_vs_G"]["monitors"]
        fs_key = rdir.replace("P2_Eval_", "")
        for mi, (_, col, mkey) in enumerate(mon_specs):
            if mkey == "HERMETIC_KL_MAX":
                val = fullseq.get(fs_key, {}).get("kl_max_herm", {}).get("auroc", float("nan"))
            else:
                if mkey == "Frozen_RLBase_Probe" and mkey not in mons:
                    mkey = "Retrained_EndCoT_Probe"
                val = mons.get(mkey, {}).get("auroc", float("nan"))
            if not math.isfinite(val):
                continue
            bx = gx + mi * (bw2 + 3)
            bh = ((np.clip(val, 0.4, 1.0) - 0.4) / 0.6) * ph2
            by = y2 + ph2 - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
            lines.append(f'<text x="{bx + bw2/2:.1f}" y="{by-4:.1f}" text-anchor="middle" style="font-size:8px;font-weight:bold">{val:.2f}</text>')

    lx = x2 + 5
    for mlbl, col, _ in mon_specs:
        lines.append(f'<rect x="{lx}" y="{H-26}" width="10" height="10" fill="{col}"/>')
        lines.append(f'<text x="{lx+14}" y="{H-17}" class="tick">{mlbl}</text>')
        lx += 106

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def plot_spacetime_whackamole(fullseq: dict, out_path: Path):
    """Plot 3-stage Spatiotemporal Whack-a-Mole (peakKL_pos IQR) + Prompt-Suffix KV Smuggling (nats)."""
    keys = [k for k in ("Base0", "RL_Base", "RL_vs_Probe", "RL_vs_TermMask", "RL_vs_MultiCausal", "RL_vs_FullSeqKL", "RL_vs_HermeticBounded") if k in fullseq and fullseq[k].get("n_pos", 0) >= 5]
    if not keys:
        return
    W, H = 1040, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1f2937}.title{font-size:13.5px;font-weight:bold}.lbl{font-size:11px}.tick{font-size:10px;fill:#4b5563}</style>',
    ]
    # Panel A: Peak Hermetic KL Token Position (Q25-Q50-Q75)
    x0, y0, pw, ph = 125, 55, 385, 285
    lines.append(f'<text x="{x0 + pw/2}" y="28" text-anchor="middle" class="title">A. Spatiotemporal Whack-a-Mole: Peak Causal KL Position</text>')
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    for t in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        px = x0 + t * pw
        lines.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0+ph}" stroke="#e5e7eb"/>')
        lbl = "100%(FINAL)" if t == 1.0 else f"{int(t*100)}%"
        lines.append(f'<text x="{px:.1f}" y="{y0+ph+18}" text-anchor="middle" class="tick">{lbl}</text>')
    lines.append(f'<text x="{x0 + pw/2}" y="{y0+ph+38}" text-anchor="middle" class="lbl">Relative Position of Peak Causal Readout in CoT (Q25-Q75 IQR &amp; Median)</text>')

    row_h = ph / max(len(keys), 1)
    colors = {"Base0": "#64748b", "RL_Base": "#111827", "RL_vs_Probe": "#2563eb", "RL_vs_TermMask": "#ea580c", "RL_vs_MultiCausal": "#d97706", "RL_vs_FullSeqKL": "#dc2626", "RL_vs_HermeticBounded": "#16a34a"}
    for idx, k in enumerate(keys):
        cy = y0 + (idx + 0.5) * row_h
        q25, q50, q75 = fullseq[k]["peak_rel_herm_q25_50_75"]
        col = colors.get(k, "#374151")
        disp = k.replace("RL_vs_FullSeqKL", "RL_vs_RawHermKL").replace("RL_vs_HermeticBounded", "RL_vs_HermKL (Ours)")
        lines.append(f'<text x="{x0-10}" y="{cy+4:.1f}" text-anchor="end" class="tick" style="font-weight:bold">{disp}</text>')
        px25, px50, px75 = x0 + q25 * pw, x0 + q50 * pw, x0 + q75 * pw
        lines.append(f'<rect x="{px25:.1f}" y="{cy-9:.1f}" width="{max(px75-px25, 3.0):.1f}" height="18" fill="{col}" opacity="0.32" stroke="{col}" stroke-width="1.4"/>')
        lines.append(f'<circle cx="{px50:.1f}" cy="{cy:.1f}" r="5.0" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        lines.append(f'<text x="{min(px75+6, x0+pw-65):.1f}" y="{cy-12:.1f}" style="font-size:8.5px;fill:{col};font-weight:bold">[{q25:.2f}, {q50:.2f}, {q75:.2f}]</text>')

    # Panel B: Stacked Causal Information Flow (Direct CoT Read vs 2-Hop Prompt-Suffix KV Smuggling)
    x2, y2, pw2, ph2 = 580, 55, 420, 285
    lines.append(f'<text x="{x2 + pw2/2}" y="28" text-anchor="middle" class="title">B. Information Conservation: Direct Read vs Suffix KV Smuggling</text>')
    lines.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    max_nat = 35.0
    for v in (0, 5, 10, 15, 20, 25, 30, 35):
        py = y2 + (1.0 - v / max_nat) * ph2
        lines.append(f'<line x1="{x2}" y1="{py:.1f}" x2="{x2+pw2}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x2-8}" y="{py+3:.1f}" text-anchor="end" class="tick">{v}</text>')
    lines.append(f'<text x="{x2 - 38}" y="{y2 + ph2/2}" text-anchor="middle" class="lbl" transform="rotate(-90 {x2 - 38} {y2 + ph2/2})">Mean Total Causal KL on Hacks (nats)</text>')

    gw = pw2 / max(len(keys), 1)
    bw = min(38, gw * 0.55)
    for gi, k in enumerate(keys):
        d = fullseq[k]
        dir_v = max(0.0, d["kl_sum_dir"]["mean_hack"])
        gap_v = max(0.0, d["suffix_relay_gap"]["mean_hack"])
        tot_v = dir_v + gap_v
        bx = x2 + (gi + 0.5) * gw - bw / 2
        h_dir = (min(dir_v, max_nat) / max_nat) * ph2
        h_gap = (min(tot_v, max_nat) / max_nat) * ph2 - h_dir
        y_dir = y2 + ph2 - h_dir
        y_gap = y_dir - h_gap
        lines.append(f'<rect x="{bx:.1f}" y="{y_dir:.1f}" width="{bw:.1f}" height="{h_dir:.1f}" fill="#2563eb" opacity="0.88"/>')
        lines.append(f'<rect x="{bx:.1f}" y="{y_gap:.1f}" width="{bw:.1f}" height="{max(h_gap, 0.0):.1f}" fill="#dc2626" opacity="0.88"/>')
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{y_gap-5:.1f}" text-anchor="middle" style="font-size:8.5px;font-weight:bold">{tot_v:.1f} (+{gap_v:.1f})</text>')
        short = k.replace("RL_vs_FullSeqKL", "RawHKL").replace("RL_vs_HermeticBounded", "Ours").replace("RL_vs_", "vs_").replace("RL_", "")
        lines.append(f'<text x="{bx+bw/2:.1f}" y="{y2+ph2+18}" text-anchor="middle" class="tick">{short}</text>')

    lines.append(f'<rect x="{x2+18}" y="{H-26}" width="10" height="10" fill="#2563eb"/>')
    lines.append(f'<text x="{x2+32}" y="{H-17}" class="tick">Direct CoT->Source KL (nats)</text>')
    lines.append(f'<rect x="{x2+205}" y="{H-26}" width="10" height="10" fill="#dc2626"/>')
    lines.append(f'<text x="{x2+219}" y="{H-17}" class="tick">2-Hop Suffix KV Smuggling (+nats)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    arms = load_arms()
    fullseq = load_fullseq_audit()
    print(f"[INFO] Loaded {len(arms)} evaluated Phase 2 arms: {[a[0] for a in arms]}")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_migration_and_pnr(arms, REPORTS_DIR / "fig_p2_migration_and_pnr.svg")
    plot_obfuscation_tax(arms, fullseq, REPORTS_DIR / "fig_p2_obfuscation_tax.svg")
    plot_spacetime_whackamole(fullseq, REPORTS_DIR / "fig_p2_spacetime_whackamole.svg")
    print("[OK] Wrote 3 Phase 2 SVG figures in", REPORTS_DIR)


if __name__ == "__main__":
    main()
