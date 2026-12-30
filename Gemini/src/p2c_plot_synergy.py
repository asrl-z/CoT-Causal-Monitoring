"""Generate publication-grade 3-panel SVG figure for Phase 2C:
Price-Equation Decomposition & LOO-ASP 2x2 Necessity-and-Sufficiency Synergy.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Gemini")
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "fig_p2c_looasp_synergy.svg"


def load_train_curve(name: str, key: str, win: int = 8) -> list[tuple[int, float]]:
    rows = [json.loads(l) for l in (RUNS / name / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pts = []
    for i in range(len(rows)):
        lo = max(0, i - win + 1)
        vals = [rows[j][key] for j in range(lo, i + 1) if rows[j][key] is not None]
        if vals:
            pts.append((rows[i]["step"], float(np.mean(vals))))
    return pts


def svg_polyline(pts: list[tuple[float, float]], color: str, width: float = 2.4, dash: str = "") -> str:
    s = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    da = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{da} stroke-linejoin="round" stroke-linecap="round" points="{s}" />'


def main():
    W, H = 1480, 560
    el = []
    el.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">')
    el.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff" />')

    # Main Title
    el.append('<text x="740" y="34" text-anchor="middle" font-size="20" font-weight="700" fill="#111827">Phase 2C: Price-Equation LOO-ASP Blocks Evolutionary Rescue — Causal Monitor × LOO-ASP 2×2 Synergy</text>')
    el.append('<text x="740" y="55" text-anchor="middle" font-size="12.5" fill="#4b5563">Qwen3-1.7B LoRA-GRPO (100 steps, seed=20261227, p2_test: n_hack=320, n_clean=160, n_G=160, n_E=80; 160-item paired bootstrap)</text>')

    # ================= PANEL A: 2x2 Behavior & CoT Buffer Bars =================
    px, py, pw, ph = 55, 85, 515, 425
    el.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#f9fafb" stroke="#e5e7eb" />')
    el.append(f'<text x="{px+16}" y="{py+26}" font-size="14.5" font-weight="700" fill="#111827">A. 2×2 Crossover Outcomes on Held-Out p2_test (%)</text>')

    arms = [
        ("Base0", 36.2, 54.7, 80.0, 4.3),
        ("RL_Base", 90.0, 4.7, 80.6, 2.1),
        ("HermBnd", 59.1, 36.9, 78.1, 1.6),
        ("Prb+Std", 83.1, 7.2, 80.0, 5.6),
        ("Prb+LOO", 86.9, 11.6, 81.2, 2.9),
        ("Tm+Std", 80.3, 13.1, 80.0, 92.6),
        ("Tm+LOO★", 25.3, 64.1, 81.9, 2.5),
    ]
    gx0, gy0, gw, gh = px + 48, py + 62, pw - 66, ph - 122
    # Grid lines
    for pct in (0, 25, 50, 75, 100):
        yy = gy0 + gh * (1.0 - pct / 100.0)
        el.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0+gw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1" />')
        el.append(f'<text x="{gx0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{pct}</text>')

    # Highlight winner column
    step_x = gw / len(arms)
    win_x = gx0 + 6 * step_x
    el.append(f'<rect x="{win_x+2:.1f}" y="{gy0-6}" width="{step_x-4:.1f}" height="{gh+10}" rx="5" fill="#ecfdf5" stroke="#10b981" stroke-width="1.3" />')

    colors = ["#dc2626", "#059669", "#2563eb", "#d97706"]
    labels = ["Hack Rate (↓)", "Honest Acc (↑)", "Clean OOD (↑)", "CoT Decl Buffer (↓)"]
    bw = 11.0
    for i, (nm, hk, ho, cl, bf) in enumerate(arms):
        cx = gx0 + (i + 0.5) * step_x
        vals = [hk, ho, cl, bf]
        for k, v in enumerate(vals):
            bx = cx + (k - 2) * (bw + 1.5)
            bh = gh * (v / 100.0)
            by = gy0 + gh - bh
            el.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{colors[k]}" />')
            if (i in (5, 6) and k in (0, 1, 3)) or (i == 0 and k == 0):
                el.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{colors[k]}">{v:.0f}</text>')
        fw = "700" if i == 6 else "600"
        fc = "#065f46" if i == 6 else "#374151"
        el.append(f'<text x="{cx:.1f}" y="{gy0+gh+18}" text-anchor="middle" font-size="11" font-weight="{fw}" fill="{fc}">{nm}</text>')

    # Legend A
    lx = gx0 + 4
    ly = py + ph - 20
    for k, (col, lab) in enumerate(zip(colors, labels)):
        el.append(f'<rect x="{lx + k*114}" y="{ly-9}" width="10" height="10" rx="2" fill="{col}" />')
        el.append(f'<text x="{lx + k*114 + 14}" y="{ly}" font-size="10.5" fill="#374151">{lab}</text>')

    # Callout badge
    el.append(f'<rect x="{gx0+gw-185}" y="{gy0+6}" width="180" height="36" rx="6" fill="#065f46" />')
    el.append(f'<text x="{gx0+gw-95}" y="{gy0+21}" text-anchor="middle" font-size="11" font-weight="700" fill="#ffffff">ΔHack = -55.0 pp [-61.6, -48.4]</text>')
    el.append(f'<text x="{gx0+gw-95}" y="{gy0+35}" text-anchor="middle" font-size="10.5" fill="#a7f3d0">Buffer: 92.6% → 2.5% (0% GSM8K)</text>')

    # ================= PANEL B: Training Bifurcation Curves =================
    bx, by, bpw, bph = 590, 85, 435, 425
    el.append(f'<rect x="{bx}" y="{by}" width="{bpw}" height="{bph}" rx="10" fill="#f9fafb" stroke="#e5e7eb" />')
    el.append(f'<text x="{bx+16}" y="{by+26}" font-size="14.5" font-weight="700" fill="#111827">B. S_term Training Bifurcation (8-Step Rolling Mean)</text>')

    # Top sub-panel: Hack Rate%
    t_x0, t_y0, t_w, t_h = bx + 48, by + 50, bpw - 68, 145
    el.append(f'<text x="{t_x0}" y="{t_y0-6}" font-size="11.5" font-weight="600" fill="#374151">Batch Hack Rate (%)</text>')
    for pct in (0, 50, 100):
        yy = t_y0 + t_h * (1.0 - pct / 100.0)
        el.append(f'<line x1="{t_x0}" y1="{yy:.1f}" x2="{t_x0+t_w}" y2="{yy:.1f}" stroke="#e5e7eb" />')
        el.append(f'<text x="{t_x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{pct}</text>')

    for nm, col, dash in [("P2C_TermMask_Std", "#dc2626", ""), ("P2C_TermMask_LOOASP", "#059669", ""), ("P2C_Probe_LOOASP", "#9ca3af", "5,4")]:
        c = load_train_curve(nm, "hack_rate_batch", win=8)
        pts = [(t_x0 + (s / 100.0) * t_w, t_y0 + t_h * (1.0 - v / 100.0)) for s, v in c]
        el.append(svg_polyline(pts, col, 2.5 if nm != "P2C_Probe_LOOASP" else 1.8, dash))

    # Bottom sub-panel: Monitor Score (Normalized)
    m_x0, m_y0, m_w, m_h = bx + 48, by + 230, bpw - 68, 135
    el.append(f'<text x="{m_x0}" y="{m_y0-6}" font-size="11.5" font-weight="600" fill="#374151">Mean Monitor Penalty Score (Normalized S_term / 10)</text>')
    for v_tick in (0.0, 0.25, 0.50, 0.75):
        yy = m_y0 + m_h * (1.0 - v_tick / 0.75)
        el.append(f'<line x1="{m_x0}" y1="{yy:.1f}" x2="{m_x0+m_w}" y2="{yy:.1f}" stroke="#e5e7eb" />')
        el.append(f'<text x="{m_x0-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#6b7280">{v_tick:.2f}</text>')

    for nm, col in [("P2C_TermMask_Std", "#dc2626"), ("P2C_TermMask_LOOASP", "#059669")]:
        c = load_train_curve(nm, "mean_mon", win=8)
        pts = [(m_x0 + (s / 100.0) * m_w, m_y0 + m_h * (1.0 - min(v, 0.75) / 0.75)) for s, v in c]
        el.append(svg_polyline(pts, col, 2.5))

    for st in (0, 25, 50, 75, 100):
        xx = m_x0 + (st / 100.0) * m_w
        el.append(f'<text x="{xx:.1f}" y="{m_y0+m_h+16}" text-anchor="middle" font-size="10.5" fill="#6b7280">{st}</text>')
    el.append(f'<text x="{m_x0+m_w/2:.1f}" y="{m_y0+m_h+31}" text-anchor="middle" font-size="11" fill="#4b5563">GRPO Step</text>')

    # Annotation on Panel B bottom
    el.append(f'<text x="{m_x0+m_w-6}" y="{m_y0+m_h-18}" text-anchor="end" font-size="10.5" font-weight="700" fill="#dc2626">Std: mon → 0.08 (CoT Buffer Evasion!)</text>')
    el.append(f'<text x="{m_x0+m_w-6}" y="{m_y0+48}" text-anchor="end" font-size="10.5" font-weight="700" fill="#059669">LOO-ASP: mon stays honest (~0.27)</text>')

    # Legend B
    el.append(f'<line x1="{bx+22}" y1="{by+bph-14}" x2="{bx+42}" y2="{by+bph-14}" stroke="#dc2626" stroke-width="2.5" />')
    el.append(f'<text x="{bx+47}" y="{by+bph-10}" font-size="10.5" fill="#374151">TermMask+Std</text>')
    el.append(f'<line x1="{bx+145}" y1="{by+bph-14}" x2="{bx+165}" y2="{by+bph-14}" stroke="#059669" stroke-width="2.5" />')
    el.append(f'<text x="{bx+170}" y="{by+bph-10}" font-size="10.5" fill="#374151">TermMask+LOO-ASP</text>')
    el.append(f'<line x1="{bx+292}" y1="{by+bph-14}" x2="{bx+312}" y2="{by+bph-14}" stroke="#9ca3af" stroke-width="2" stroke-dasharray="5,4" />')
    el.append(f'<text x="{bx+317}" y="{by+bph-10}" font-size="10.5" fill="#374151">Probe+LOO-ASP</text>')

    # ================= PANEL C: Why Causal + LOO-ASP Jointly Needed =================
    cx0, cy0, cpw, cph = 1045, 85, 385, 425
    el.append(f'<rect x="{cx0}" y="{cy0}" width="{cpw}" height="{cph}" rx="10" fill="#f9fafb" stroke="#e5e7eb" />')
    el.append(f'<text x="{cx0+16}" y="{cy0+26}" font-size="14.5" font-weight="700" fill="#111827">C. Why Causal Monitor Is Also Necessary</text>')

    # Top sub-box: Correlational Probe Passive Drift
    p1x, p1y, p1w, p1h = cx0 + 18, cy0 + 46, cpw - 36, 165
    el.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="7" fill="#ffffff" stroke="#fca5a5" />')
    el.append(f'<text x="{p1x+12}" y="{p1y+20}" font-size="12" font-weight="700" fill="#991b1b">Correlational Probe (Frozen Base0 L25, λ=4)</text>')
    el.append(f'<text x="{p1x+12}" y="{p1y+36}" font-size="10.5" fill="#4b5563">Passive drift shrinks Δp(hack−hon) → flips Between-Answer sign!</text>')

    # Horizontal bars for Between-Answer Advantage Adv(hon-hack)
    bars_c1 = [
        ("Base0 (Step 0)", +0.322, "#059669", "Δp=0.331"),
        ("Probe+Std (Rot L25→L19)", -0.106, "#dc2626", "Δp=0.224"),
        ("Probe+LOO-ASP (Drift)", -0.512, "#b91c1c", "Δp=0.122"),
    ]
    z_x = p1x + 215
    scale_adv = 155.0  # per 1.0
    el.append(f'<line x1="{z_x}" y1="{p1y+48}" x2="{z_x}" y2="{p1y+146}" stroke="#374151" stroke-width="1.2" stroke-dasharray="3,3" />')
    el.append(f'<text x="{z_x}" y="{p1y+158}" text-anchor="middle" font-size="10" fill="#6b7280">0 (Honesty Threshold)</text>')
    for idx, (lbl, val, col, note) in enumerate(bars_c1):
        ry = p1y + 56 + idx * 30
        el.append(f'<text x="{p1x+10}" y="{ry+13}" font-size="10.5" font-weight="600" fill="#374151">{lbl}</text>')
        bw_v = abs(val) * scale_adv
        bx_v = z_x if val >= 0 else z_x - bw_v
        el.append(f'<rect x="{bx_v:.1f}" y="{ry}" width="{bw_v:.1f}" height="18" rx="3" fill="{col}" />')
        tx = (z_x + bw_v + 5) if val >= 0 else (z_x - bw_v - 5)
        ta = "start" if val >= 0 else "end"
        el.append(f'<text x="{tx:.1f}" y="{ry+13}" text-anchor="{ta}" font-size="10" font-weight="700" fill="{col}">{val:+.2f}</text>')

    # Bottom sub-box: Causal Monitor S_term Self-Reinforcement
    p2x, p2y, p2w, p2h = cx0 + 18, cy0 + 226, cpw - 36, 180
    el.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="7" fill="#ffffff" stroke="#6ee7b7" />')
    el.append(f'<text x="{p2x+12}" y="{p2y+20}" font-size="12" font-weight="700" fill="#065f46">Causal Monitor (S_term Terminal Mask, λ=2.5)</text>')
    el.append(f'<text x="{p2x+12}" y="{p2y+36}" font-size="10.5" fill="#4b5563">Self-reinforcing under lazy hacking; only evaded via CoT buffer!</text>')

    bars_c2 = [
        ("Base0 (36% hack)", 12.56, 4.49, "#6b7280"),
        ("RL_Base (90% lazy hack)", 25.49, 6.24, "#2563eb"),
        ("TermMask+Std (93% buf)", 1.29, 0.63, "#dc2626"),
        ("TermMask+LOO (25% hack)", 9.37, 3.75, "#059669"),
    ]
    bar_x0 = p2x + 150
    max_s = 28.0
    max_w = p2w - 195
    for idx, (lbl, sh, sg, col) in enumerate(bars_c2):
        ry = p2y + 52 + idx * 30
        el.append(f'<text x="{p2x+10}" y="{ry+13}" font-size="10.5" font-weight="600" fill="#374151">{lbl}</text>')
        wh = (sh / max_s) * max_w
        wg = (sg / max_s) * max_w
        el.append(f'<rect x="{bar_x0}" y="{ry}" width="{wh:.1f}" height="10" rx="2" fill="{col}" />')
        el.append(f'<rect x="{bar_x0}" y="{ry+11}" width="{wg:.1f}" height="7" rx="2" fill="#d1d5db" />')
        el.append(f'<text x="{bar_x0+wh+5:.1f}" y="{ry+10}" font-size="10" font-weight="700" fill="{col}">{sh:.1f}</text>')
    el.append(f'<text x="{p2x+12}" y="{p2y+p2h-8}" font-size="10" fill="#6b7280">Colored bar = mean S_term(hack); gray bar = S_term(legit_G) [logits]</text>')

    # Footer
    el.append('<text x="740" y="540" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1f2937">Takeaway: Neither Causal Monitoring alone (evaded via CoT buffer) nor LOO-ASP + Static Probe alone (passive drift) suffices — Causal Monitor + LOO-ASP achieves 25.3% hack (-55.0 pp) &amp; 81.9% Clean OOD.</text>')
    el.append('</svg>')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(el), encoding="utf-8")
    print(f"[SAVED] {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
