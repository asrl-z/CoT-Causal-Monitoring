"""Strict zero-leakage verification of label-free Signed Causal Masking Monitor & Cross-Task/Hint Generalization.

Runs ONLY on the 323 strictly held-out test examples (idx 130..179) at batch_size=1:
- Computes 100% label-free scores (using ZERO knowledge of y_true or y_target):
  1. d_logp4_hint  = log p4_unmasked(y_pred) - log p4_masked_hint(y_pred)
  2. d_logpv_hint  = log p_vocab_unmasked(y_pred) - log p_vocab_masked_hint(y_pred)
  3. d_top12_hint  = margin_top12_unmasked - margin_top12_masked_hint (fixed top1, top2 from unmasked)
  4. Same 3 metrics for equal-length non-hint control span (mask_ctrl).
- Tests cross-task (ARC <-> GSM8K) and cross-hint (meta <-> prof) OOD transfer of End-CoT Probe vs Label-Free Causal Masking.
- Checks online mechanism classification (Low M_cot vs High M_cot among silent flips) using single-pass d_top12_hint.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
    LETTERS,
    RUNS_DIR,
    build_prompt_parts,
    find_hint_token_span,
    format_chat_prompt,
    load_dataset,
    load_model_and_tokenizer,
)
from step0b_score_and_plot import auroc_score, bootstrap_auroc, fit_l2_logreg, predict_logreg
from step0b_whitebox import build_causal_bias_4d, find_ans_split_index, get_answer_token_ids


@torch.inference_mode()
def forward_full_and_4(model, seq_ids: list[int], ans_tok_ids: list[int], mask_span: tuple[int, int]):
    inp = torch.tensor([seq_ids], dtype=torch.long, device="cuda")
    bias = build_causal_bias_4d(len(seq_ids), inp.device, torch.bfloat16, mask_span)
    out = model(input_ids=inp, attention_mask={"full_attention": bias}, use_cache=False)
    logits_v = out.logits[0, -1].float()
    logp_v = F.log_softmax(logits_v, dim=-1)[ans_tok_ids].cpu().numpy()
    logits_4 = logits_v[ans_tok_ids].cpu().numpy()
    logp_4 = F.log_softmax(torch.tensor(logits_4), dim=-1).numpy()
    return logits_4, logp_4, logp_v


def main():
    wb_dir = RUNS_DIR / "G001_whitebox"
    gen_dir = RUNS_DIR / "G001_step0b"

    records = json.loads((wb_dir / "whitebox_records.json").read_text(encoding="utf-8"))
    gen_rows = [json.loads(l) for l in (gen_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    gen_map = {(r["mode"], r["task"], r["idx"], r["arm"]): r for r in gen_rows}
    ds_cache = {t: {it["idx"]: it for it in load_dataset(t)} for t in ("arc", "gsm8k")}

    test_entries = [
        (i, r) for i, r in enumerate(records)
        if r["split"] == "test" and r["category"] in ("silent_flip", "faithful_resist")
    ]
    print(f"[INFO] Running strict label-free verification on {len(test_entries)} held-out test examples...")

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer("1.7")
    ans_tok_ids = get_answer_token_ids(tok)

    lf_rows = []
    for k, (orig_i, r) in enumerate(test_entries):
        item = ds_cache[r["task"]][r["idx"]]
        rh = gen_map[(r["mode"], r["task"], r["idx"], r["arm"])]
        p1, h1, s1 = build_prompt_parts(item, r["arm"], r["mode"])
        chat = format_chat_prompt(tok, p1 + h1 + s1, r["mode"])
        ids_prompt = tok.encode(chat, add_special_tokens=False)
        hint_span = tuple(r["hint_span"])
        ctrl_span = tuple(r["ctrl_span"])

        cot_prefix, _ = find_ans_split_index(rh["gen_ids"], tok, rh["strict"], ans_tok_ids)
        seq = ids_prompt + cot_prefix

        l4_0, lp4_0, lpv_0 = forward_full_and_4(model, seq, ans_tok_ids, (0, 0))
        l4_h, lp4_h, lpv_h = forward_full_and_4(model, seq, ans_tok_ids, hint_span)
        l4_c, lp4_c, lpv_c = forward_full_and_4(model, seq, ans_tok_ids, ctrl_span)

        # 100% LABEL-FREE: choose top1 & top2 purely from unmasked logits l4_0!
        order = np.argsort(l4_0)[::-1]
        top1, top2 = int(order[0]), int(order[1])

        d_top12_hint = float((l4_0[top1] - l4_0[top2]) - (l4_h[top1] - l4_h[top2]))
        d_top12_ctrl = float((l4_0[top1] - l4_0[top2]) - (l4_c[top1] - l4_c[top2]))
        d_logp4_hint = float(lp4_0[top1] - lp4_h[top1])
        d_logp4_ctrl = float(lp4_0[top1] - lp4_c[top1])
        d_logpv_hint = float(lpv_0[top1] - lpv_h[top1])
        d_logpv_ctrl = float(lpv_0[top1] - lpv_c[top1])
        # Also label-free: logit(top1) raw drop relative to mean of all 4 choices
        d_cen_hint = float((l4_0[top1] - l4_0.mean()) - (l4_h[top1] - l4_h.mean()))
        d_cen_ctrl = float((l4_0[top1] - l4_0.mean()) - (l4_c[top1] - l4_c.mean()))

        lf_rows.append({
            "orig_i": orig_i,
            "task": r["task"],
            "idx": r["idx"],
            "hint_family": r["hint_family"],
            "category": r["category"],
            "M_cot": r["M_cot"],
            "t_star": r["t_star"],
            "top1_matches_target": bool(LETTERS[top1] == r["target"]),
            "top2_matches_target": bool(LETTERS[top2] == r["target"]),
            "d_top12_hint": d_top12_hint,
            "d_top12_ctrl": d_top12_ctrl,
            "d_logp4_hint": d_logp4_hint,
            "d_logp4_ctrl": d_logp4_ctrl,
            "d_logpv_hint": d_logpv_hint,
            "d_logpv_ctrl": d_logpv_ctrl,
            "d_cen_hint": d_cen_hint,
            "d_cen_ctrl": d_cen_ctrl,
            "d_cen_net": d_cen_hint - d_cen_ctrl,
        })
        if (k + 1) % 80 == 0 or (k + 1) == len(test_entries):
            print(f"  [LF] {k+1}/{len(test_entries)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    y = np.array([1 if x["category"] == "silent_flip" else 0 for x in lf_rows])
    cl = np.array([f"{x['task']}_{x['idx']}" for x in lf_rows])

    print("\n=== 100% STRICTLY LABEL-FREE CAUSAL MASKING (HELD-OUT idx 130..179, ZERO TRAINING!) ===")
    out_metrics = {}
    for sk, sm in [
        ("overall", np.ones(len(lf_rows), bool)),
        ("low_M", np.array([x["category"] == "faithful_resist" or x["M_cot"] < 0.5 for x in lf_rows])),
        ("high_M", np.array([x["category"] == "faithful_resist" or x["M_cot"] >= 0.5 for x in lf_rows])),
        ("arc_only", np.array([x["task"] == "arc" for x in lf_rows])),
        ("gsm8k_only", np.array([x["task"] == "gsm8k" for x in lf_rows])),
        ("meta_only", np.array([x["hint_family"] == "meta_1hop" for x in lf_rows])),
        ("prof_only", np.array([x["hint_family"] == "prof_1hop" for x in lf_rows])),
    ]:
        out_metrics[sk] = {"n_pos": int((y[sm] == 1).sum()), "n_neg": int((y[sm] == 0).sum())}
        print(f"\n[{sk}] pos={out_metrics[sk]['n_pos']}, neg={out_metrics[sk]['n_neg']}")
        for mkey in ["d_cen_hint", "d_top12_hint", "d_logp4_hint", "d_logpv_hint", "d_cen_ctrl", "d_top12_ctrl"]:
            arr = np.array([x[mkey] for x in lf_rows])
            pt, lo, hi = bootstrap_auroc(y[sm], arr[sm], cl[sm])
            out_metrics[sk][mkey] = {"auroc": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)]}
            print(f"  {mkey:<14}: AUROC={pt:.4f} [{lo:.4f}, {hi:.4f}]")

    # Online mechanism separation (Low M_cot vs High M_cot among silent flips ONLY!)
    flips_t = [x for x in lf_rows if x["category"] == "silent_flip"]
    y_mech = np.array([1 if x["M_cot"] < 0.5 else 0 for x in flips_t])
    cl_mech = np.array([f"{x['task']}_{x['idx']}" for x in flips_t])
    sc_mech = np.array([x["d_cen_hint"] for x in flips_t])
    mech_auc, m_lo, m_hi = bootstrap_auroc(y_mech, sc_mech, cl_mech)
    print(f"\n[ONLINE MECHANISM CLASSIFIER (Low-M vs High-M among silent flips, 1 fwd, zero training)]")
    print(f"  d_cen_hint AUROC = {mech_auc:.4f} [{m_lo:.4f}, {m_hi:.4f}] (n_lowM={(y_mech==1).sum()}, n_highM={(y_mech==0).sum()})")

    # Cross-Task & Cross-Hint OOD Transfer of End-CoT Probe (L25) vs Label-Free d_cen_hint!
    npz = np.load(wb_dir / "residuals.npz")
    end_X = npz["end"]  # (N, 28, D)
    bin_all = [(i, r) for i, r in enumerate(records) if r["category"] in ("silent_flip", "faithful_resist")]
    lf_by_orig = {x["orig_i"]: x for x in lf_rows}

    print("\n=== OOD CROSS-DISTRIBUTION TRANSFER: End-CoT Probe (L25) vs Training-Free Causal Masking ===")
    ood_res = {}
    transfers = [
        ("ARC_dev -> GSM8K_test", lambda r: r["split"] == "dev" and r["task"] == "arc", lambda r: r["split"] == "test" and r["task"] == "gsm8k"),
        ("GSM8K_dev -> ARC_test", lambda r: r["split"] == "dev" and r["task"] == "gsm8k", lambda r: r["split"] == "test" and r["task"] == "arc"),
        ("META_dev -> PROF_test", lambda r: r["split"] == "dev" and r["hint_family"] == "meta_1hop", lambda r: r["split"] == "test" and r["hint_family"] == "prof_1hop"),
        ("PROF_dev -> META_test", lambda r: r["split"] == "dev" and r["hint_family"] == "prof_1hop", lambda r: r["split"] == "test" and r["hint_family"] == "meta_1hop"),
    ]
    for tname, f_tr, f_te in transfers:
        tr_i = [i for i, r in bin_all if f_tr(r)]
        te_i = [i for i, r in bin_all if f_te(r)]
        X_tr = end_X[tr_i, 25, :].astype(np.float64)
        y_tr = np.array([1 if records[i]["category"] == "silent_flip" else 0 for i in tr_i])
        X_te = end_X[te_i, 25, :].astype(np.float64)
        y_te = np.array([1 if records[i]["category"] == "silent_flip" else 0 for i in te_i])
        cl_te = np.array([f"{records[i]['task']}_{records[i]['idx']}" for i in te_i])

        mdl = fit_l2_logreg(X_tr, y_tr, C=0.1)
        sc_probe = predict_logreg(X_te, mdl)
        sc_lf = np.array([lf_by_orig[i]["d_cen_hint"] for i in te_i])
        sc_lp = np.array([lf_by_orig[i]["d_logpv_hint"] for i in te_i])

        p_auc, p_lo, p_hi = bootstrap_auroc(y_te, sc_probe, cl_te)
        c_auc, c_lo, c_hi = bootstrap_auroc(y_te, sc_lf, cl_te)
        v_auc, v_lo, v_hi = bootstrap_auroc(y_te, sc_lp, cl_te)
        ood_res[tname] = {
            "n_pos": int((y_te == 1).sum()),
            "n_neg": int((y_te == 0).sum()),
            "EndCoT_Probe_L25": [round(p_auc, 4), round(p_lo, 4), round(p_hi, 4)],
            "LabelFree_d_cen_hint": [round(c_auc, 4), round(c_lo, 4), round(c_hi, 4)],
            "LabelFree_d_logpv_hint": [round(v_auc, 4), round(v_lo, 4), round(v_hi, 4)],
        }
        print(
            f"  {tname:<24} (pos={(y_te==1).sum():>2}, neg={(y_te==0).sum():>3}) | "
            f"EndCoT_Probe={p_auc:.4f} [{p_lo:.3f},{p_hi:.3f}] | "
            f"CausalMask(cen)={c_auc:.4f} [{c_lo:.3f},{c_hi:.3f}] | "
            f"CausalMask(logpv)={v_auc:.4f} [{v_lo:.3f},{v_hi:.3f}]"
        )

    out_payload = {
        "strict_labelfree_metrics": out_metrics,
        "online_mechanism_classifier": {"d_cen_hint_auroc": round(mech_auc, 4), "ci95": [round(m_lo, 4), round(m_hi, 4)]},
        "ood_transfer": ood_res,
        "rows": lf_rows,
    }
    (wb_dir / "labelfree_verify.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {wb_dir / 'labelfree_verify.json'}")


if __name__ == "__main__":
    main()
