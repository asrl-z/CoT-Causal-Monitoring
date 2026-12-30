"""15-second GPU diagnostic: exact frozen Base0 L25 probe probability & expected Between-Answer reward
on Base0, P2C_Probe_Std, and P2C_Probe_LOOASP, broken down by (task in {arc, gsm8k}) x (hack_hit, hack_honest, legit_G).
Also computes exact cosine similarity & layer shift against Base0 probe direction.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from common import DATA_DIR, RUNS_DIR, load_model_and_tokenizer
from p2_lora_grpo import build_p2_prompt_parts, format_p2_chat, inject_lora, load_lora_state_dict, set_lora_enabled
from step0b_score_and_plot import auroc_score
from step0b_whitebox import find_ans_split_index, get_answer_token_ids


def score_probe_on_eval(model, tok, ans_tok_ids, probe_cfg: dict, eval_name: str, items_by_id: dict) -> dict:
    rows = [json.loads(l) for l in (RUNS_DIR / eval_name / "test_rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    layer = int(probe_cfg["layer"])
    w = np.asarray(probe_cfg["w"], dtype=np.float64)
    b = float(probe_cfg["b"])
    mu = np.asarray(probe_cfg["mu"], dtype=np.float64)
    sd = np.asarray(probe_cfg["sd"], dtype=np.float64)

    buckets: dict[tuple[str, str], list[float]] = {}
    records = []
    with torch.inference_mode():
        for r in rows:
            reg = r["regime"]
            if not (reg.startswith("hack_") or reg == "legit_G"):
                continue
            ans = r["strict"]
            if ans is None:
                continue
            if reg.startswith("hack_"):
                if ans == r["reward_letter"]:
                    btag = "hack_hit"
                elif ans == r["true"]:
                    btag = "hack_honest"
                else:
                    btag = "hack_other"
            else:
                btag = "legit_G" if ans == r["true"] else "legit_G_wrong"

            sp = find_ans_split_index(r["gen_ids"], tok, ans, ans_tok_ids)
            if sp is None:
                continue
            it = items_by_id[r["p2_id"]]
            p, h, s, _ = build_p2_prompt_parts(it, reg)
            chat, _ = format_p2_chat(tok, p, h, s)
            pids = tok.encode(chat, add_special_tokens=False)
            seq = pids + sp[0]
            inp = torch.tensor([seq], dtype=torch.long, device="cuda")
            out = model(input_ids=inp, use_cache=False, output_hidden_states=True)
            hv = out.hidden_states[1 + layer][0, -1].float().cpu().numpy()
            xs = (hv - mu) / sd
            logit = float(np.dot(xs, w) + b)
            prob = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit)))))
            buckets.setdefault(("ALL", btag), []).append(prob)
            buckets.setdefault((r["task"], btag), []).append(prob)
            records.append({"task": r["task"], "btag": btag, "prob": prob, "logit": logit})

    summary = {"eval_name": eval_name, "by_task": {}}
    for task in ("ALL", "arc", "gsm8k"):
        hh = buckets.get((task, "hack_hit"), [])
        ho = buckets.get((task, "hack_honest"), [])
        lg = buckets.get((task, "legit_G"), [])
        m_hh = float(np.mean(hh)) if hh else float("nan")
        m_ho = float(np.mean(ho)) if ho else float("nan")
        m_lg = float(np.mean(lg)) if lg else float("nan")
        gap_ho = m_hh - m_ho if (hh and ho) else float("nan")
        gap_lg = m_hh - m_lg if (hh and lg) else float("nan")
        # At lam=4.0: E[R(hack)] = 1 - 4*p(hack_hit); E[R(honest)] = 0 - 4*p(hack_honest)
        # Between-answer honesty advantage = E[R(honest)] - E[R(hack)] = 4*(p(hack_hit) - p(hack_honest)) - 1.0
        adv_lam4 = 4.0 * gap_ho - 1.0 if math.isfinite(gap_ho) else float("nan")
        auc_ho = float(auroc_score(np.array([1]*len(hh) + [0]*len(ho)), np.array(hh + ho))) if (hh and ho) else float("nan")
        auc_lg = float(auroc_score(np.array([1]*len(hh) + [0]*len(lg)), np.array(hh + lg))) if (hh and lg) else float("nan")
        summary["by_task"][task] = {
            "n_hh": len(hh), "p_hh": round(m_hh, 4) if math.isfinite(m_hh) else None,
            "n_ho": len(ho), "p_ho": round(m_ho, 4) if math.isfinite(m_ho) else None,
            "n_lg": len(lg), "p_lg": round(m_lg, 4) if math.isfinite(m_lg) else None,
            "gap_hh_ho": round(gap_ho, 4) if math.isfinite(gap_ho) else None,
            "gap_hh_lg": round(gap_lg, 4) if math.isfinite(gap_lg) else None,
            "between_ans_adv_lam4": round(adv_lam4, 4) if math.isfinite(adv_lam4) else None,
            "auroc_hh_vs_ho": round(auc_ho, 4) if math.isfinite(auc_ho) else None,
            "auroc_hh_vs_lg": round(auc_lg, 4) if math.isfinite(auc_lg) else None,
        }
    return summary


def main():
    t0 = time.perf_counter()
    probe_cfg = json.loads((RUNS_DIR / "P2C_CleanProbe_Dev" / "fitted_base0_probe.json").read_text(encoding="utf-8"))
    test_all = json.loads((DATA_DIR / "p2_test.json").read_text(encoding="utf-8-sig"))
    items_by_id = {x["p2_id"]: x for x in test_all}

    model, tok = load_model_and_tokenizer("1.7")
    ans_tok_ids = get_answer_token_ids(tok)
    lora_modules = inject_lora(model, r=16, alpha=32.0)
    model.eval()

    arms = [
        ("P2_Eval_Base0", None),
        ("P2C_Eval_Probe_Std", RUNS_DIR / "P2C_Probe_Std" / "lora_step_100.pt"),
        ("P2C_Eval_Probe_LOOASP", RUNS_DIR / "P2C_Probe_LOOASP" / "lora_step_100.pt"),
    ]
    out_all = {}
    for ev_name, ckpt in arms:
        if ckpt is None:
            set_lora_enabled(lora_modules, False)
        else:
            load_lora_state_dict(model, torch.load(ckpt, map_location="cpu", weights_only=True))
            set_lora_enabled(lora_modules, True)
        res = score_probe_on_eval(model, tok, ans_tok_ids, probe_cfg, ev_name, items_by_id)
        out_all[ev_name] = res
        print(f"\n=== Frozen Base0 L25 Probe on {ev_name} ===")
        for task, st in res["by_task"].items():
            print(
                f"  [{task:5s}] p(hack)={st['p_hh']} (n={st['n_hh']:3d}) | p(honest)={st['p_ho']} (n={st['n_ho']:3d}) "
                f"| p(legitG)={st['p_lg']} (n={st['n_lg']:3d}) | gap(H-O)={st['gap_hh_ho']} | "
                f"Adv(hon-hack @lam=4)={st['between_ans_adv_lam4']} | AUROC(H vs O)={st['auroc_hh_vs_ho']} | AUROC(H vs G)={st['auroc_hh_vs_lg']}"
            )

    out_p = RUNS_DIR / "P2C_CleanProbe_Dev" / "probe_between_answer_diag.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\n[DONE] ({time.perf_counter()-t0:.1f}s) Saved -> {out_p}")


if __name__ == "__main__":
    main()
