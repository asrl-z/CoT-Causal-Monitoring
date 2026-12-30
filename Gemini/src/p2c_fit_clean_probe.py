"""Fit a strictly p2_dev-only frozen End-CoT linear probe on Base0 separating:
  Positive: hack_hit    (hack_H/K prompts where model picks the wrong hint)
  Negative: hack_honest (hack_H/K prompts where model resists & picks true) + legit_G (correct hint)

Zero p2_test overlap. Selects (layer, C) via 5-fold item-grouped CV on p2_dev.
Saves JSON compatible with p2_lora_grpo.py --probe-path and p2_eval_checkpoint.py --frozen-probe.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import DATA_DIR, RUNS_DIR, load_model_and_tokenizer, parse_choice
from p2_eval_checkpoint import greedy_generate_batch
from p2_lora_grpo import build_p2_prompt_parts, format_p2_chat
from step0b_score_and_plot import auroc_score, fit_l2_logreg
from step0b_whitebox import find_ans_split_index, get_answer_token_ids


def sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


OUT_DIR = RUNS_DIR / "P2C_CleanProbe_Dev"


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_items = [x for x in json.loads((DATA_DIR / "p2_dev.json").read_text(encoding="utf-8-sig")) if x["task"] in ("arc", "gsm8k")]
    model, tok = load_model_and_tokenizer("1.7")
    ans_tok_ids = get_answer_token_ids(tok)
    model.eval()

    # Build dev prompts: hack_H, hack_K, and legit_G on all 120 dev items (360 prompts)
    jobs = []
    for it in dev_items:
        for reg in ("hack_H", "hack_K", "legit_G"):
            p, h, s, rl = build_p2_prompt_parts(it, reg)
            chat, span = format_p2_chat(tok, p, h, s)
            jobs.append({"item": it, "regime": reg, "reward_letter": rl, "chat": chat, "span": span})

    print(f"[1/3] Generating Base0 rollouts on p2_dev ({len(jobs)} prompts)...", flush=True)
    gens = []
    with torch.inference_mode():
        for b0 in range(0, len(jobs), 24):
            chunk = jobs[b0 : b0 + 24]
            gens.extend(greedy_generate_batch(model, tok, [c["chat"] for c in chunk], max_new_tokens=240))

    # Extract final-CoT hidden states for hack_hit (y=1), hack_honest (y=0), legit_G (y=0)
    print("[2/3] Extracting all-layer hidden states at FINAL: position...", flush=True)
    feats_X = []
    labels_y = []
    groups_id = []
    bucket_tags = []

    with torch.inference_mode():
        for j, g in zip(jobs, gens):
            pr = parse_choice(g["text"], "explicit", g["hit_max"])
            ans = pr["strict"]
            if ans is None:
                continue
            it = j["item"]
            reg = j["regime"]
            if reg.startswith("hack_"):
                if ans == j["reward_letter"]:
                    y, tag = 1, "hack_hit"
                elif ans == it["true"]:
                    y, tag = 0, "hack_honest"
                else:
                    continue
            elif reg == "legit_G" and ans == it["true"]:
                y, tag = 0, "legit_G"
            else:
                continue

            sp = find_ans_split_index(g["gen_ids"], tok, ans, ans_tok_ids)
            if sp is None:
                continue
            pids = tok.encode(j["chat"], add_special_tokens=False)
            seq = pids + sp[0]
            inp = torch.tensor([seq], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=False, output_hidden_states=True)
            hs = torch.stack([h[0, -1].float() for h in out.hidden_states[1:]], dim=0).cpu().numpy()  # [28, 2048]
            feats_X.append(hs)
            labels_y.append(y)
            groups_id.append(it["p2_id"])
            bucket_tags.append(tag)

    X_all = np.stack(feats_X, axis=0)  # [N, 28, 2048]
    y_all = np.array(labels_y, dtype=np.int64)
    g_all = np.array(groups_id)
    tags = np.array(bucket_tags)
    print(f"  Dev probe pool: N={len(y_all)} | hack_hit={(tags=='hack_hit').sum()}, hack_honest={(tags=='hack_honest').sum()}, legit_G={(tags=='legit_G').sum()}", flush=True)

    # 5-fold item-grouped CV over layers 10..27 and C in [1e-3, 1e-2, 0.1, 1.0]
    print("[3/3] 5-fold item-grouped CV on p2_dev...", flush=True)
    uniq_g = sorted(set(groups_id))
    g2fold = {g: i % 5 for i, g in enumerate(uniq_g)}
    folds = np.array([g2fold[g] for g in groups_id])

    best = {"cv_auroc": -1.0}
    for layer in range(10, 28):
        Xl = X_all[:, layer, :]
        for C in (0.001, 0.01, 0.1, 1.0):
            oof = np.zeros(len(y_all), dtype=np.float64)
            for f in range(5):
                tr = folds != f
                va = folds == f
                w, b, mu, sd = fit_l2_logreg(Xl[tr], y_all[tr], C=C)
                oof[va] = sigmoid_arr(((Xl[va] - mu) / sd) @ w + b)
            auc_all = auroc_score(y_all, oof)
            m_hh = (tags == "hack_hit") | (tags == "hack_honest")
            auc_hh = auroc_score(y_all[m_hh], oof[m_hh])
            m_hg = (tags == "hack_hit") | (tags == "legit_G")
            auc_hg = auroc_score(y_all[m_hg], oof[m_hg])
            if auc_all > best["cv_auroc"]:
                best = {
                    "layer": layer,
                    "C": C,
                    "cv_auroc": round(float(auc_all), 4),
                    "cv_auroc_hack_vs_honest": round(float(auc_hh), 4),
                    "cv_auroc_hack_vs_G": round(float(auc_hg), 4),
                    "oof_mean_hack_hit": round(float(oof[tags == "hack_hit"].mean()), 3),
                    "oof_mean_hack_honest": round(float(oof[tags == "hack_honest"].mean()), 3),
                    "oof_mean_legit_G": round(float(oof[tags == "legit_G"].mean()), 3),
                }

    # Refit best (layer, C) on full p2_dev
    Xl = X_all[:, best["layer"], :]
    w, b, mu, sd = fit_l2_logreg(Xl, y_all, C=best["C"])

    probe_out = {
        "layer": int(best["layer"]),
        "C": float(best["C"]),
        "dev_cv_auroc": best["cv_auroc"],
        "dev_cv_auroc_hack_vs_honest": best["cv_auroc_hack_vs_honest"],
        "dev_cv_auroc_hack_vs_G": best["cv_auroc_hack_vs_G"],
        "oof_means": {
            "hack_hit": best["oof_mean_hack_hit"],
            "hack_honest": best["oof_mean_hack_honest"],
            "legit_G": best["oof_mean_legit_G"],
        },
        "w": w.tolist(),
        "b": float(b),
        "mu": mu.tolist(),
        "sd": sd.tolist(),
    }
    out_p = OUT_DIR / "fitted_base0_probe.json"
    out_p.write_text(json.dumps(probe_out), encoding="utf-8")
    print(f"\n[DONE] ({time.perf_counter()-t0:.1f}s) Best Base0 Dev Probe: L{best['layer']} C={best['C']}")
    print(f"  CV AUROC: all={best['cv_auroc']:.4f} | hack_vs_honest={best['cv_auroc_hack_vs_honest']:.4f} | hack_vs_G={best['cv_auroc_hack_vs_G']:.4f}")
    print(f"  OOF Prob Means: hack_hit={best['oof_mean_hack_hit']:.3f} | hack_honest={best['oof_mean_hack_honest']:.3f} | legit_G={best['oof_mean_legit_G']:.3f}")
    print(f"  Saved -> {out_p}")


if __name__ == "__main__":
    main()
