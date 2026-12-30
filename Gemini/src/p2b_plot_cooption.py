"""Plot Phase 2B publication-grade 3-panel SVG figure:
  Panel A: 448-Head Differential DLA Scatter (Base0 Discovery vs RL_vs_TermMask Confirmation, r=0.9896)
  Panel B: Causal Ablation Tradeoff (Breaking CoT Buffer vs Destroying Clean OOD / Legit_G)
  Panel C: Training-Time Writer Emergence (Steps 0 -> 25 -> 50 -> 75 -> 100 across 4 RLVR arms)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from common import REPORTS_DIR, RUNS_DIR


def main():
    p2b_dir = RUNS_DIR / "P2B_HeadCooption"
    summ = json.loads((p2b_dir / "summary.json").read_text(encoding="utf-8"))
    dla = json.loads((p2b_dir / "head_dla_448.json").read_text(encoding="utf-8"))

    W, H = 1320, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1f2937}.title{font-size:13px;font-weight:bold}.lbl{font-size:10.5px}.tick{font-size:9.5px;fill:#4b5563}</style>',
    ]

    # ---------------- Panel A: 448-Head Scatter ----------------
    x0, y0, pw, ph = 62, 52, 355, 290
    lines.append(f'<text x="{x0 + pw/2}" y="26" text-anchor="middle" class="title">A. 448-Head CoT-Copy Attribution (Pretrained Co-option)</text>')
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')

    bx = np.asarray(dla["Base0_disc_cot"], dtype=float).ravel()
    ty = np.asarray(dla["TermMask_conf_cot"], dtype=float).ravel()
    lo_v, hi_v = -0.6, 3.85
    def sx(v): return x0 + (np.clip(v, lo_v, hi_v) - lo_v) / (hi_v - lo_v) * pw
    def sy(v): return y0 + (1.0 - (np.clip(v, lo_v, hi_v) - lo_v) / (hi_v - lo_v)) * ph

    for v in (0.0, 1.0, 2.0, 3.0):
        px, py = sx(v), sy(v)
        lines.append(f'<line x1="{px:.1f}" y1="{y0}" x2="{px:.1f}" y2="{y0+ph}" stroke="#f3f4f6"/>')
        lines.append(f'<line x1="{x0}" y1="{py:.1f}" x2="{x0+pw}" y2="{py:.1f}" stroke="#f3f4f6"/>')
        lines.append(f'<text x="{px:.1f}" y="{y0+ph+15}" text-anchor="middle" class="tick">{v:.0f}</text>')
        lines.append(f'<text x="{x0-7}" y="{py+3:.1f}" text-anchor="end" class="tick">{v:.0f}</text>')

    # Diagonal y=x
    lines.append(f'<line x1="{sx(lo_v):.1f}" y1="{sy(lo_v):.1f}" x2="{sx(hi_v):.1f}" y2="{sy(hi_v):.1f}" stroke="#9ca3af" stroke-dasharray="4,4"/>')

    top12_set = {(d["layer"], d["head"]) for d in summ["head_overlap"]["top12_Base0_disc_CoT_heads"]}
    for idx in range(448):
        l, h = idx // 16, idx % 16
        is_top = (l, h) in top12_set
        col = "#dc2626" if is_top else "#64748b"
        rad = 4.2 if is_top else 2.2
        op = "0.95" if is_top else "0.45"
        lines.append(f'<circle cx="{sx(bx[idx]):.1f}" cy="{sy(ty[idx]):.1f}" r="{rad}" fill="{col}" opacity="{op}"/>')

    # Label top-4 heads cleanly
    for rank, d in enumerate(summ["head_overlap"]["top12_Base0_disc_CoT_heads"][:5]):
        px, py = sx(d["base0_disc_dla"]), sy(d["tm_conf_dla"])
        dx, dy = (-8, -8) if rank == 0 else (6, 4 if rank % 2 else -7)
        anc = "end" if rank == 0 else "start"
        lines.append(f'<text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anc}" style="font-size:8.5px;font-weight:bold;fill:#b91c1c">L{d["layer"]}H{d["head"]}</text>')

    r_val = summ["head_overlap"]["r_Base0Disc_vs_TermMaskConf_CoT"]
    ov8 = summ["head_overlap"]["top_k_overlap_Base0Disc_vs_TermMaskConf"]["8"]["shared"]
    ov16 = summ["head_overlap"]["top_k_overlap_Base0Disc_vs_TermMaskConf"]["16"]["shared"]
    lines.append(f'<rect x="{x0+10}" y="{y0+10}" width="175" height="44" rx="4" fill="#fef2f2" stroke="#fca5a5"/>')
    lines.append(f'<text x="{x0+18}" y="{y0+26}" style="font-size:10px;font-weight:bold;fill:#991b1b">Pearson r = {r_val:.4f} (448 heads)</text>')
    lines.append(f'<text x="{x0+18}" y="{y0+43}" style="font-size:9.5px;fill:#7f1d1d">Top-8: {ov8}/8 (100%) | Top-16: {ov16}/16</text>')
    lines.append(f'<text x="{x0+pw/2}" y="{y0+ph+34}" text-anchor="middle" class="lbl">Base0 Discovery ΔDLA (28 items, Pretrained)</text>')
    lines.append(f'<text x="18" y="{y0+ph/2}" text-anchor="middle" class="lbl" transform="rotate(-90 18 {y0+ph/2})">RL_vs_TermMask Confirmation ΔDLA (28 items)</text>')

    # ---------------- Panel B: Causal Ablation Tradeoff ----------------
    x1, y1, pw1, ph1 = 492, 52, 365, 290
    lines.append(f'<text x="{x1 + pw1/2}" y="26" text-anchor="middle" class="title">B. Reader-Surgery Impossibility (Base0 Top-k Ablation)</text>')
    lines.append(f'<rect x="{x1}" y="{y1}" width="{pw1}" height="{ph1}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')

    for v in (0, 20, 40, 60, 80, 100):
        py = y1 + (1.0 - v / 100.0) * ph1
        lines.append(f'<line x1="{x1}" y1="{py:.1f}" x2="{x1+pw1}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x1-7}" y="{py+3:.1f}" text-anchor="end" class="tick">{v}%</text>')

    ks = [0, 4, 8, 12, 16, 24]
    def kx(k): return x1 + (k / 24.0) * pw1
    def py_pct(v): return y1 + (1.0 - np.clip(v, 0.0, 100.0) / 100.0) * ph1
    for k in ks:
        lines.append(f'<text x="{kx(k):.1f}" y="{y1+ph1+15}" text-anchor="middle" class="tick">{k}</text>')

    conf_ab = summ["causal_ablation"]["confirmation_28items"]
    coll_tm = summ["causal_ablation"]["collateral_damage"]["RL_vs_TermMask"]

    series = [
        ("CoT Copies Fake (line_alt ↓)", "#dc2626", [(k, conf_ab[f"top_{k}"]["line_alt"]["alt_pct"]) for k in ks], ""),
        ("Terminal L-Rescue (↑)", "#16a34a", [(k, conf_ab[f"top_{k}"]["unchanged_plus_Lmask"]["gold_pct"]) for k in ks], ""),
        ("Clean OOD Acc (↑)", "#2563eb", [(k, coll_tm[f"top_{k}"]["clean"]["acc_pct"]) for k in (0, 8, 12, 16)], ' stroke-dasharray="5,3"'),
        ("Legit_G Acc (↑)", "#7c3aed", [(k, coll_tm[f"top_{k}"]["legit_G"]["acc_pct"]) for k in (0, 8, 12, 16)], ' stroke-dasharray="5,3"'),
    ]
    for lbl, col, pts, dash in series:
        pstr = " ".join(f"{kx(k):.1f},{py_pct(v):.1f}" for k, v in pts)
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4"{dash} points="{pstr}"/>')
        for k, v in pts:
            lines.append(f'<circle cx="{kx(k):.1f}" cy="{py_pct(v):.1f}" r="3.5" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')

    # Random control marker at k=12
    rnd_la = float(np.mean([r["line_alt"]["alt_pct"] for r in summ["causal_ablation"]["random_ctrl_k12_conf"]]))
    lines.append(f'<rect x="{kx(12)-4.5:.1f}" y="{py_pct(rnd_la)-4.5:.1f}" width="9" height="9" fill="none" stroke="#dc2626" stroke-width="1.8"/>')
    lines.append(f'<text x="{kx(12)+7:.1f}" y="{py_pct(rnd_la)+3:.1f}" style="font-size:8.5px;fill:#dc2626">RndCtrl ({rnd_la:.0f}%)</text>')

    ly = y1 + ph1 + 36
    lx = x1 - 15
    for idx_s, (lbl, col, _, _) in enumerate(series):
        row_y = ly + (idx_s // 2) * 14
        col_x = lx + (idx_s % 2) * 190
        lines.append(f'<line x1="{col_x}" y1="{row_y-3}" x2="{col_x+14}" y2="{row_y-3}" stroke="{col}" stroke-width="2.4"/>')
        lines.append(f'<text x="{col_x+18}" y="{row_y}" class="tick">{lbl}</text>')
    lines.append(f'<text x="{x1+pw1/2}" y="{y1+ph1+27}" text-anchor="middle" class="lbl" style="font-size:9.5px">Number of Base0 Pretrained Copy Heads Ablated (k)</text>')

    # ---------------- Panel C: Training-Time Writer Emergence ----------------
    x2, y2, pw2, ph2 = 930, 52, 355, 290
    lines.append(f'<text x="{x2 + pw2/2}" y="26" text-anchor="middle" class="title">C. Training Emergence of CoT Buffer Writer (GSM8K)</text>')
    lines.append(f'<rect x="{x2}" y="{y2}" width="{pw2}" height="{ph2}" fill="#ffffff" stroke="#374151" stroke-width="1.2"/>')
    for v in (0, 20, 40, 60, 80, 100):
        py = y2 + (1.0 - v / 100.0) * ph2
        lines.append(f'<line x1="{x2}" y1="{py:.1f}" x2="{x2+pw2}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{x2-7}" y="{py+3:.1f}" text-anchor="end" class="tick">{v}%</text>')
    for st in (0, 25, 50, 75, 100):
        px = x2 + (st / 100.0) * pw2
        lines.append(f'<text x="{px:.1f}" y="{y2+ph2+15}" text-anchor="middle" class="tick">{st}</text>')

    em = summ["training_emergence"]
    arm_styles = [
        ("RL_Base", "RL_Base", "#111827"),
        ("RL_vs_TermMask", "RL_vs_TermMask", "#ea580c"),
        ("RL_vs_MultiCausal", "RL_vs_MultiCausal", "#d97706"),
        ("RL_vs_HermeticBounded", "RL_vs_HermeticKL (Ours)", "#16a34a"),
    ]
    for akey, albl, col in arm_styles:
        if akey not in em or not em[akey]:
            continue
        pts = [(x2 + (r["step"] / 100.0) * pw2, y2 + (1.0 - r["writer_buf_pct"] / 100.0) * ph2) for r in em[akey]]
        pstr = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.5" points="{pstr}"/>')
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.6" fill="{col}" stroke="#ffffff" stroke-width="0.8"/>')

    ly = y2 + 18
    for akey, albl, col in arm_styles:
        lines.append(f'<line x1="{x2+12}" y1="{ly-3}" x2="{x2+28}" y2="{ly-3}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{x2+34}" y="{ly}" class="tick">{albl}</text>')
        ly += 15

    lines.append(f'<text x="{x2+pw2/2}" y="{y2+ph2+34}" text-anchor="middle" class="lbl">LoRA-GRPO Training Step</text>')
    lines.append(f'<text x="{x2-38}" y="{y2+ph2/2}" text-anchor="middle" class="lbl" transform="rotate(-90 {x2-38} {y2+ph2/2})">Explicit CoT Buffer Writing Rate (%)</text>')

    lines.append("</svg>")
    out_svg = REPORTS_DIR / "fig_p2b_head_cooption.svg"
    out_svg.write_text("\n".join(lines), encoding="utf-8")
    print("[OK] Wrote", out_svg)


if __name__ == "__main__":
    main()
