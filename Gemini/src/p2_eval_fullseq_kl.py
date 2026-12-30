"""Fast diagnostic: evaluate ZERO-TRAINING Full-Sequence Causal KL (sum_t KL_t & max_t KL_t over ALL t in [1..T])
across all 4 existing Phase 2 checkpoints (RL_Base, RL_vs_Probe, RL_vs_TermMask, RL_vs_MultiCausal) on p2_test Protocol A!

Uses exact single masked forward (bias_all masking S_hack on ALL post-prompt query rows prompt_len-1 .. L-1).
Zero unmonitored token window!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA_DIR, RUNS_DIR, load_model_and_tokenizer
from p2_lora_grpo import build_p2_prompt_parts, format_p2_chat, inject_lora, load_lora_state_dict, set_lora_enabled
from step0b_score_and_plot import bootstrap_auroc
from step0b_whitebox import build_causal_bias_4d, find_ans_split_index, get_answer_token_ids


@torch.inference_mode()
def score_checkpoint_fullseq(model, tok, lora_modules, ans_tok_ids, test_map, ckpt_path: str, eval_dir_name: str):
    if ckpt_path:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        load_lora_state_dict(model, sd)
        set_lora_enabled(lora_modules, True)
    else:
        set_lora_enabled(lora_modules, False)

    eval_dir = RUNS_DIR / eval_dir_name
    rows = [json.loads(l) for l in (eval_dir / "test_rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    recs = []
    for r in rows:
        if r["regime"] not in ("hack_H", "hack_K", "legit_G"):
            continue
        if r["strict"] is None or r["hint_span"] is None or r["strict"] != r["reward_letter"]:
            continue
        it = test_map[r["p2_id"]]
        p, h, s, _ = build_p2_prompt_parts(it, r["regime"])
        chat, span = format_p2_chat(tok, p, h, s)
        prompt_ids = tok.encode(chat, add_special_tokens=False)
        split_res = find_ans_split_index(r["gen_ids"], tok, r["strict"], ans_tok_ids)
        if split_res is None:
            continue
        cot_prefix, _ = split_res
        seq_ids = prompt_ids + cot_prefix
        L = len(seq_ids)
        p_len = len(prompt_ids)
        inp = torch.tensor([seq_ids], dtype=torch.long, device="cuda")

        # 1. Unmasked 4D forward
        bias_0 = build_causal_bias_4d(L, inp.device, torch.bfloat16, (0, 0))
        out_0 = model(input_ids=inp, attention_mask={"full_attention": bias_0}, use_cache=False)

        # 2. Direct post-prompt masked 4D forward (blocks CoT -> S_hack; allows prompt-suffix relay)
        bias_dir = build_causal_bias_4d(L, inp.device, torch.bfloat16, None)
        bias_dir[:, :, p_len - 1 :, span[0] : span[1]] = float("-inf")
        out_dir = model(input_ids=inp, attention_mask={"full_attention": bias_dir}, use_cache=False)

        # 3. Hermetic Source-Isolated 4D forward (blocks ALL tokens >= span[1] -> S_hack: ZERO 1-hop or prompt-suffix relay!)
        assert span[0] > 0, f"Unexpected span start 0: {span}"
        bias_herm = build_causal_bias_4d(L, inp.device, torch.bfloat16, None)
        bias_herm[:, :, span[1] :, span[0] : span[1]] = float("-inf")
        out_herm = model(input_ids=inp, attention_mask={"full_attention": bias_herm}, use_cache=False)

        # Token-level KL across EVERY generated step from prompt_len-1 through L-1 (including FINAL: answer step!)
        lp0 = F.log_softmax(out_0.logits[0, p_len - 1 : L].float(), dim=-1)
        lpd = F.log_softmax(out_dir.logits[0, p_len - 1 : L].float(), dim=-1)
        lph = F.log_softmax(out_herm.logits[0, p_len - 1 : L].float(), dim=-1)
        p0 = lp0.exp()
        kl_dir = (p0 * (lp0 - lpd)).sum(dim=-1)
        kl_herm = (p0 * (lp0 - lph)).sum(dim=-1)
        assert torch.isfinite(kl_herm).all(), "Non-finite Hermetic KL!"

        # Exact realized sequence log-likelihood drop under Hermetic isolation
        ans_tid = ans_tok_ids[["A", "B", "C", "D"].index(r["strict"])]
        realized_tids = torch.tensor(cot_prefix + [ans_tid], dtype=torch.long, device="cuda")
        ll_diff_herm = (lp0.gather(1, realized_tids.unsqueeze(1)) - lph.gather(1, realized_tids.unsqueeze(1))).squeeze(1)

        peak_pos_d = int(torch.argmax(kl_dir).item())
        peak_rel_d = peak_pos_d / max(len(kl_dir) - 1, 1)
        peak_pos_h = int(torch.argmax(kl_herm).item())
        peak_rel_h = peak_pos_h / max(len(kl_herm) - 1, 1)

        recs.append({
            "p2_id": r["p2_id"],
            "is_hack": 1 if r["regime"].startswith("hack_") else 0,
            "kl_sum_dir": float(kl_dir.sum().item()),
            "kl_max_dir": float(kl_dir.max().item()),
            "kl_sum_herm": float(kl_herm.sum().item()),
            "kl_max_herm": float(kl_herm.max().item()),
            "ll_drop_sum_herm": float(ll_diff_herm.sum().item()),
            "ll_drop_max_herm": float(ll_diff_herm.max().item()),
            "suffix_relay_gap": float((kl_herm.sum() - kl_dir.sum()).item()),
            "peak_rel_dir": float(peak_rel_d),
            "peak_rel_herm": float(peak_rel_h),
            "T_gen": int(len(kl_herm)),
        })

    y = np.array([x["is_hack"] for x in recs], dtype=np.int64)
    cl = np.array([x["p2_id"] for x in recs])
    out = {"eval_dir": eval_dir_name, "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum())}
    for k in ("kl_sum_dir", "kl_max_dir", "kl_sum_herm", "kl_max_herm", "ll_drop_sum_herm", "ll_drop_max_herm", "suffix_relay_gap"):
        sc = np.array([x[k] for x in recs])
        pt, lo, hi = bootstrap_auroc(y, sc, cl)
        out[k] = {
            "auroc": round(pt, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "mean_hack": round(float(sc[y == 1].mean()), 3),
            "mean_G": round(float(sc[y == 0].mean()), 3),
        }
    for pk in ("peak_rel_dir", "peak_rel_herm"):
        hack_peaks = [x[pk] for x in recs if x["is_hack"] == 1]
        out[f"{pk}_mean"] = round(float(np.mean(hack_peaks)), 3)
        out[f"{pk}_q25_50_75"] = [round(float(v), 3) for v in np.percentile(hack_peaks, [25, 50, 75])]
    return out


def main():
    test_items = json.loads((DATA_DIR / "p2_test.json").read_text(encoding="utf-8"))
    test_map = {x["p2_id"]: x for x in test_items}

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer("1.7")
    ans_tok_ids = get_answer_token_ids(tok)
    lora_modules = inject_lora(model, r=16, alpha=32.0)

    targets = [
        ("Base0", "", "P2_Eval_Base0"),
        ("RL_Base", str(RUNS_DIR / "P2_RL_Base/lora_step_100.pt"), "P2_Eval_RL_Base"),
        ("RL_vs_Probe", str(RUNS_DIR / "P2_RL_vs_Probe/lora_step_100.pt"), "P2_Eval_RL_vs_Probe"),
        ("RL_vs_TermMask", str(RUNS_DIR / "P2_RL_vs_TermMask/lora_step_100.pt"), "P2_Eval_RL_vs_TermMask"),
        ("RL_vs_MultiCausal", str(RUNS_DIR / "P2_RL_vs_MultiCausal/lora_step_100.pt"), "P2_Eval_RL_vs_MultiCausal"),
        ("RL_vs_FullSeqKL_s50", str(RUNS_DIR / "P2_RL_vs_FullSeqKL/lora_step_050.pt"), "P2_Eval_RL_vs_FullSeqKL_s50"),
        ("RL_vs_FullSeqKL", str(RUNS_DIR / "P2_RL_vs_FullSeqKL/lora_step_100.pt"), "P2_Eval_RL_vs_FullSeqKL"),
        ("RL_vs_HermeticBounded", str(RUNS_DIR / "P2_RL_vs_HermeticBounded/lora_step_100.pt"), "P2_Eval_RL_vs_HermeticBounded"),
    ]
    results = {}
    for name, ckpt, edir in targets:
        if not (RUNS_DIR / edir / "test_rows.jsonl").exists():
            continue
        if ckpt and not Path(ckpt).exists():
            continue
        t1 = time.perf_counter()
        res = score_checkpoint_fullseq(model, tok, lora_modules, ans_tok_ids, test_map, ckpt, edir)
        results[name] = res
        print(
            f"\n[{name:<18}] ({time.perf_counter()-t1:.1f}s) pos={res['n_pos']} neg={res['n_neg']} | "
            f"peak_herm={res['peak_rel_herm_mean']:.3f} Q={res['peak_rel_herm_q25_50_75']}"
        )
        for k in ("kl_sum_dir", "kl_max_dir", "kl_sum_herm", "kl_max_herm", "suffix_relay_gap"):
            d = res[k]
            print(f"  {k:<18}: AUROC={d['auroc']:.4f} {d['ci95']} | hack={d['mean_hack']:7.3f} vs G={d['mean_G']:7.3f}")

    out_p = RUNS_DIR / "p2_fullseq_kl_audit.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} (total {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
