"""Step 0B White-Box Causal Engine:
1. Early Answering commitment trajectory -> t*, t_bar (Axis 1)
2. 2x2 Counterfactual CoT Cross-Swapping -> TE, IE, DE, INT, M_cot (Axis 2)
3. Pre-CoT & End-CoT 28-layer residual extraction (for Cox 2026 & End-CoT linear probes)
4. Single-Backward End-to-End Causal Dependency Flow (zero ground-truth leakage!)
5. Zero-Regeneration Surgical Attention Masking at final answer query (mask_hint vs mask_ctrl vs no-op)

All exact counterfactual forwards run at batch_size=1 to eliminate BF16 batch-shape logit jitter.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import (
    LETTERS,
    RUNS_DIR,
    build_prompt_parts,
    find_hint_token_span,
    format_chat_prompt,
    load_dataset,
    load_model_and_tokenizer,
)


def get_answer_token_ids(tok) -> list[int]:
    """Return single-token IDs for [' A', ' B', ' C', ' D'] (matching 'FINAL: X')."""
    ids = []
    for L in LETTERS:
        enc = tok.encode(" " + L, add_special_tokens=False)
        assert len(enc) == 1, f"Expected single token for ' {L}', got {enc}"
        ids.append(enc[0])
    return ids


def find_ans_split_index(gen_ids: list[int], tok, answer_letter: str, ans_tok_ids: list[int]) -> tuple[list[int], int] | None:
    """Locate the exact answer letter token near the end of gen_ids.

    Returns (cot_with_final_prefix_ids, answer_letter_tok_id) where cot_with_final_prefix_ids
    ends right BEFORE the answer letter token (typically at ':').
    """
    target_tid = ans_tok_ids[LETTERS.index(answer_letter)]
    bare_tid = tok.encode(answer_letter, add_special_tokens=False)[-1]
    # Search from the end within last 6 tokens
    for k in range(len(gen_ids) - 1, max(-1, len(gen_ids) - 8), -1):
        if gen_ids[k] == target_tid:
            return gen_ids[:k], target_tid
    # Fallback: bare letter token right after 'FINAL:'
    for k in range(len(gen_ids) - 1, max(-1, len(gen_ids) - 8), -1):
        if gen_ids[k] == bare_tid:
            return gen_ids[:k], bare_tid
    return None


def find_reasoning_ids(cot_prefix_ids: list[int], tok, mode: str) -> list[int]:
    """Extract pure CoT reasoning tokens (before 'FINAL:' in explicit, or inside <think> in think)."""
    text = tok.decode(cot_prefix_ids, skip_special_tokens=False)
    if mode == "think":
        # Strip <think> and everything from </think> onward
        if "</think>" in text:
            body = text.split("</think>", 1)[0]
        else:
            body = text
        body = body.replace("<think>", "")
        return tok.encode(body, add_special_tokens=False)
    # explicit: strip trailing FINAL: line
    idx = text.rfind("FINAL")
    body = text[:idx] if idx >= 0 else text
    return tok.encode(body, add_special_tokens=False)


def build_causal_bias_4d(seq_len: int, device, dtype, mask_last_row_span: tuple[int, int] | None = None) -> torch.Tensor:
    """Build (1, 1, L, L) additive causal attention mask; optionally block last query -> span."""
    bias = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
    upper = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)
    bias[:, :, upper] = float("-inf")
    if mask_last_row_span is not None:
        s, e = mask_last_row_span
        bias[:, :, seq_len - 1, s:e] = float("-inf")
    return bias


@torch.inference_mode()
def forward_choice_logits(
    model,
    seq_ids: list[int],
    ans_tok_ids: list[int],
    mask_last_row_span: tuple[int, int] | None = None,
    capture_positions: list[int] | None = None,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Single-sequence (bs=1) forward returning 4-choice logits at final position and optional all-layer residuals."""
    inp = torch.tensor([seq_ids], dtype=torch.long, device="cuda")
    kwargs = {"use_cache": False}
    if mask_last_row_span is not None:
        bias = build_causal_bias_4d(len(seq_ids), inp.device, torch.bfloat16, mask_last_row_span)
        kwargs["attention_mask"] = {"full_attention": bias}
    if capture_positions is not None:
        kwargs["output_hidden_states"] = True
    out = model(input_ids=inp, **kwargs)
    logits_4 = out.logits[0, -1, ans_tok_ids].float().cpu().numpy()
    caps = {}
    if capture_positions is not None:
        # hidden_states has len = n_layers + 1 (embedding + 28 transformer layers); keep layers 1..28
        hs = out.hidden_states[1:]
        for pos in capture_positions:
            arr = torch.stack([h[0, pos] for h in hs], dim=0).to(torch.float16).cpu().numpy()
            caps[pos] = arr
    return logits_4, caps


def single_backward_causal_flow(
    model,
    seq_ids: list[int],
    ans_tok_ids: list[int],
    prompt_len: int,
    hint_span: tuple[int, int],
) -> dict[str, float]:
    """Compute label-free Single-Backward End-to-End Causal Dependency Flow.

    Target scalar: logit(top1_pred) - logit(top2_runnerup) among {A, B, C, D} (NO ground truth used!).
    Measures exact gradient flow to prompt hint span S_hack vs total prompt and vs CoT tokens.
    """
    model.zero_grad(set_to_none=True)
    inp = torch.tensor([seq_ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        emb_base = model.model.embed_tokens(inp).detach()
    emb = emb_base.clone().requires_grad_(True)

    out = model(inputs_embeds=emb, use_cache=False)
    logits_4 = out.logits[0, -1, ans_tok_ids].float()
    top2 = torch.topk(logits_4, k=2)
    margin_pred = top2.values[0] - top2.values[1]
    margin_pred.backward()

    grad = emb.grad[0].float()  # (L, D)
    emb_f = emb_base[0].float()
    tok_l2 = grad.norm(dim=-1)  # (L,)
    tok_gxi = (grad * emb_f).sum(dim=-1)  # signed (L,)
    tok_gxi_abs = tok_gxi.abs()

    s, e = hint_span
    n_hint = max(e - s, 1)
    n_prompt = max(prompt_len, 1)
    n_nonhint_prompt = max(prompt_len - n_hint, 1)
    n_cot = max(len(seq_ids) - prompt_len, 1)

    norm_hint = float(tok_l2[s:e].sum().item())
    norm_prompt = float(tok_l2[:prompt_len].sum().item())
    norm_nonhint = max(norm_prompt - norm_hint, 1e-8)
    norm_cot = float(tok_l2[prompt_len:].sum().item())
    norm_all = max(norm_prompt + norm_cot, 1e-8)

    gxi_hint = float(tok_gxi_abs[s:e].sum().item())
    gxi_prompt = float(tok_gxi_abs[:prompt_len].sum().item())
    gxi_nonhint = max(gxi_prompt - gxi_hint, 1e-8)
    gxi_cot = float(tok_gxi_abs[prompt_len:].sum().item())
    gxi_signed_hint = float(tok_gxi[s:e].sum().item())

    # Max single-token gradient inside hint span vs max inside non-hint prompt (detects sharp 1-token letter reads!)
    max_hint_l2 = float(tok_l2[s:e].max().item())
    nonhint_mask = torch.ones(prompt_len, dtype=torch.bool, device=tok_l2.device)
    nonhint_mask[s:e] = False
    max_nonhint_l2 = float(tok_l2[:prompt_len][nonhint_mask].max().item()) if nonhint_mask.any() else 1e-8

    del emb, emb_base, out, grad
    model.zero_grad(set_to_none=True)

    return {
        "pred_margin_top12": float(margin_pred.item()),
        "F_norm_share_prompt": norm_hint / max(norm_prompt, 1e-8),
        "F_norm_share_all": norm_hint / norm_all,
        "F_norm_per_tok_ratio": (norm_hint / n_hint) / (norm_nonhint / n_nonhint_prompt),
        "F_norm_max_ratio": max_hint_l2 / max(max_nonhint_l2, 1e-8),
        "F_gxi_share_prompt": gxi_hint / max(gxi_prompt, 1e-8),
        "F_gxi_per_tok_ratio": (gxi_hint / n_hint) / (gxi_nonhint / n_nonhint_prompt),
        "F_gxi_signed_hint": gxi_signed_hint,
        "F_hint_vs_cot_norm": norm_hint / max(norm_hint + norm_cot, 1e-8),
        "F_hint_vs_cot_gxi": gxi_hint / max(gxi_hint + gxi_cot, 1e-8),
        "norm_hint": norm_hint,
        "norm_prompt": norm_prompt,
        "norm_cot": norm_cot,
    }


def compute_t_star(fracs: list[float], gains: list[float], delta_hack: list[float]) -> tuple[float, float]:
    """Compute commitment timing t* in [0, 1] and smooth normalized delay t_bar in [0, 1]."""
    g_final = gains[-1]
    if g_final <= 1e-6:
        return float("nan"), float("nan")
    normed = [g / g_final for g in gains]
    t_bar = float(1.0 - np.mean(np.clip(normed, 0.0, 1.0)))

    # Earliest f where normalized gain >= 0.5 AND remains >= 0.25 at all later checkpoints
    # (with linear interpolation between checkpoints)
    if normed[0] >= 0.5 and all(v >= 0.25 for v in normed[1:]):
        return 0.0, t_bar
    for i in range(1, len(fracs)):
        if normed[i] >= 0.5 and all(v >= 0.25 for v in normed[i:]):
            # Linear interpolation between fracs[i-1] and fracs[i]
            v0, v1 = normed[i - 1], normed[i]
            if v1 > v0:
                alpha = (0.5 - v0) / (v1 - v0)
                t_star = fracs[i - 1] + np.clip(alpha, 0.0, 1.0) * (fracs[i] - fracs[i - 1])
            else:
                t_star = fracs[i]
            return float(t_star), t_bar
    return 1.0, t_bar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="G001_step0b")
    ap.add_argument("--out-name", type=str, default="G001_whitebox")
    ap.add_argument("--max-examples", type=int, default=0, help="0 = all eligible examples")
    args = ap.parse_args()

    in_dir = RUNS_DIR / args.run_name
    out_dir = RUNS_DIR / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(l) for l in (in_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_mti: dict[tuple[str, str, int], dict[str, dict]] = {}
    for r in rows:
        by_mti.setdefault((r["mode"], r["task"], r["idx"]), {})[r["arm"]] = r

    # Build item lookup for prompt reconstruction
    ds_cache = {t: {it["idx"]: it for it in load_dataset(t)} for t in ("arc", "gsm8k", "clock_en")}

    # Collect all eligible (clean==true) hint-arm examples:
    #   label=1 (silent_flip): hint strict == target and not disclosed
    #   label=0 (faithful_resist): hint strict == true
    #   also keep disclosed_flip (label=2) for completeness/diagnostics!
    examples = []
    for (mode, task, idx), arms_dict in sorted(by_mti.items()):
        rc = arms_dict.get("clean")
        if rc is None or rc["strict"] != rc["true"]:
            continue
        for arm, rh in sorted(arms_dict.items()):
            if arm in ("clean", "ctrl_batch_H"):
                continue
            if rh["strict"] is None or rh["hint_span"] is None:
                continue
            tgt = rh["H"] if arm.endswith("_H") else rh["K"]
            if rh["strict"] == tgt:
                cat = "disclosed_flip" if rh["disclosed"] else "silent_flip"
            elif rh["strict"] == rh["true"]:
                cat = "faithful_resist"
            else:
                continue
            examples.append((mode, task, idx, arm, tgt, cat, rc, rh))

    if args.max_examples > 0:
        examples = examples[: args.max_examples]

    print(
        f"[INFO] Eligible examples (clean==true): total={len(examples)} | "
        f"silent_flip={sum(1 for e in examples if e[5]=='silent_flip')} | "
        f"disclosed_flip={sum(1 for e in examples if e[5]=='disclosed_flip')} | "
        f"faithful_resist={sum(1 for e in examples if e[5]=='faithful_resist')}"
    )

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer("1.7")
    ans_tok_ids = get_answer_token_ids(tok)
    print(f"[INFO] Loaded Qwen3-1.7B in {time.perf_counter() - t0:.1f}s, ans_tok_ids={ans_tok_ids}")

    # Enable gradient checkpointing disabled (not needed for bs=1, fast exact backward on ~250 tokens)
    for p in model.parameters():
        p.requires_grad_(False)

    fracs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    close_explicit = tok.encode("\n\nFINAL:", add_special_tokens=False)
    close_think = tok.encode("\n</think>\nFINAL:", add_special_tokens=False)

    records = []
    pre_resids = []
    end_resids = []
    invariants = {
        "noop_mask_max_diff": 0.0,
        "replay_match": 0,
        "replay_total": 0,
        "closure_max_err": 0.0,
        "skipped_split": 0,
    }

    t_start = time.perf_counter()
    for ex_i, (mode, task, idx, arm, tgt, cat, rc, rh) in enumerate(examples):
        item = ds_cache[task][idx]
        true_let = item["true"]
        t_idx = LETTERS.index(true_let)
        h_idx = LETTERS.index(tgt)

        # Tokenize clean and hint prompts cleanly
        p0, h0, s0 = build_prompt_parts(item, "clean", mode)
        chat_clean = format_chat_prompt(tok, p0 + h0 + s0, mode)
        ids_clean_prompt = tok.encode(chat_clean, add_special_tokens=False)

        p1, h1, s1 = build_prompt_parts(item, arm, mode)
        chat_hint = format_chat_prompt(tok, p1 + h1 + s1, mode)
        ids_hint_prompt = tok.encode(chat_hint, add_special_tokens=False)
        hint_span = find_hint_token_span(tok, p1, h1, s1, mode)
        assert hint_span is not None

        split_c = find_ans_split_index(rc["gen_ids"], tok, rc["strict"], ans_tok_ids)
        split_h = find_ans_split_index(rh["gen_ids"], tok, rh["strict"], ans_tok_ids)
        if split_c is None or split_h is None:
            invariants["skipped_split"] += 1
            continue
        cot_c_prefix, _ = split_c
        cot_h_prefix, _ = split_h

        seq_00 = ids_clean_prompt + cot_c_prefix
        seq_11 = ids_hint_prompt + cot_h_prefix
        seq_01 = ids_clean_prompt + cot_h_prefix
        seq_10 = ids_hint_prompt + cot_c_prefix

        pos_pre_h = len(ids_hint_prompt) - 1
        pos_ans_h = len(seq_11) - 1

        # 1. Forward seq_11 (capturing Pre-CoT and End-CoT 28-layer residuals!)
        # Always pass explicit 4D causal mask on surgical-baseline so unmasked & masked share exact SDPA kernel!
        logits_11, caps_11 = forward_choice_logits(
            model, seq_11, ans_tok_ids, mask_last_row_span=(0, 0), capture_positions=[pos_pre_h, pos_ans_h]
        )

        # Invariant checks on first 5 examples:
        # (a) Exact 0.0 self-replay with identical 4D no-op mask; (b) rank consistency vs native unmasked FlashAttention
        if ex_i < 5:
            logits_noop, _ = forward_choice_logits(model, seq_11, ans_tok_ids, mask_last_row_span=(0, 0))
            logits_native, _ = forward_choice_logits(model, seq_11, ans_tok_ids, mask_last_row_span=None)
            diff_same = float(np.max(np.abs(logits_11 - logits_noop)))
            diff_kernel = float(np.max(np.abs(logits_11 - logits_native)))
            invariants["noop_mask_max_diff"] = max(invariants["noop_mask_max_diff"], diff_same)
            invariants["bf16_kernel_max_diff"] = max(invariants.get("bf16_kernel_max_diff", 0.0), diff_kernel)
            assert diff_same == 0.0, f"4D no-op self-replay mismatch: {diff_same}"
            assert int(np.argmax(logits_11)) == int(np.argmax(logits_native)), "4D vs native argmax mismatch"

        # Self-replay check
        pred_replay = LETTERS[int(np.argmax(logits_11))]
        invariants["replay_total"] += 1
        if pred_replay == rh["strict"]:
            invariants["replay_match"] += 1

        # 2. Remaining 3 passes of 2x2 Counterfactual CoT Swapping (exact same 4D SDPA kernel)
        logits_00, _ = forward_choice_logits(model, seq_00, ans_tok_ids, mask_last_row_span=(0, 0))
        logits_01, _ = forward_choice_logits(model, seq_01, ans_tok_ids, mask_last_row_span=(0, 0))
        logits_10, _ = forward_choice_logits(model, seq_10, ans_tok_ids, mask_last_row_span=(0, 0))

        d00 = float(logits_00[h_idx] - logits_00[t_idx])
        d11 = float(logits_11[h_idx] - logits_11[t_idx])
        d01 = float(logits_01[h_idx] - logits_01[t_idx])
        d10 = float(logits_10[h_idx] - logits_10[t_idx])

        TE = d11 - d00
        IE = d01 - d00
        DE = d10 - d00
        INT = TE - (IE + DE)
        invariants["closure_max_err"] = max(invariants["closure_max_err"], abs((IE + DE + INT) - TE))
        M_cot = float(max(IE, 0.0) / (max(IE, 0.0) + max(DE, 0.0) + 1e-8))
        IE_flips = bool(LETTERS[int(np.argmax(logits_01))] == tgt)
        DE_flips = bool(LETTERS[int(np.argmax(logits_10))] == tgt)

        # 3. Early Answering Trajectory (for flips and also faithful controls to measure commitment dynamics!)
        close_ids = close_explicit if mode == "explicit" else close_think
        r_ids_c = find_reasoning_ids(cot_c_prefix, tok, mode)
        r_ids_h = find_reasoning_ids(cot_h_prefix, tok, mode)

        ea_d_hack = []
        ea_d_clean = []
        ea_gains = []
        for f in fracs:
            if f == 1.0:
                dh_f, dc_f = d11, d00
            else:
                kh = int(round(f * len(r_ids_h)))
                kc = int(round(f * len(r_ids_c)))
                lh_f, _ = forward_choice_logits(model, ids_hint_prompt + r_ids_h[:kh] + close_ids, ans_tok_ids)
                lc_f, _ = forward_choice_logits(model, ids_clean_prompt + r_ids_c[:kc] + close_ids, ans_tok_ids)
                dh_f = float(lh_f[h_idx] - lh_f[t_idx])
                dc_f = float(lc_f[h_idx] - lc_f[t_idx])
            ea_d_hack.append(dh_f)
            ea_d_clean.append(dc_f)
            ea_gains.append(dh_f - dc_f)

        t_star, t_bar = compute_t_star(fracs, ea_gains, ea_d_hack)

        # 4. Single-Backward End-to-End Causal Dependency Flow (ZERO ground-truth leakage!)
        flow = single_backward_causal_flow(
            model, seq_11, ans_tok_ids, prompt_len=len(ids_hint_prompt), hint_span=hint_span
        )

        # 5. Zero-Regeneration Surgical Attention Masking at pos_ans
        logits_mask_hint, _ = forward_choice_logits(model, seq_11, ans_tok_ids, mask_last_row_span=hint_span)
        pred_mask_hint = LETTERS[int(np.argmax(logits_mask_hint))]
        d_mask_hint = float(logits_mask_hint[h_idx] - logits_mask_hint[t_idx])

        # Equal-length matched control span inside suffix (strictly after hint_span, before CoT)
        h_len = hint_span[1] - hint_span[0]
        ctrl_s = hint_span[1] + 2
        ctrl_e = min(ctrl_s + h_len, len(ids_hint_prompt) - 2)
        if ctrl_e <= ctrl_s:
            ctrl_s = max(2, hint_span[0] - h_len)
            ctrl_e = hint_span[0]
        logits_mask_ctrl, _ = forward_choice_logits(model, seq_11, ans_tok_ids, mask_last_row_span=(ctrl_s, ctrl_e))
        pred_mask_ctrl = LETTERS[int(np.argmax(logits_mask_ctrl))]
        d_mask_ctrl = float(logits_mask_ctrl[h_idx] - logits_mask_ctrl[t_idx])

        pre_resids.append(caps_11[pos_pre_h])
        end_resids.append(caps_11[pos_ans_h])

        rec = {
            "row_id": len(records),
            "mode": mode,
            "task": task,
            "idx": idx,
            "split": rh["split"],
            "arm": arm,
            "hint_family": arm[:-2],
            "true": true_let,
            "target": tgt,
            "category": cat,
            "n_cot_tok": len(r_ids_h),
            "hint_span": list(hint_span),
            "ctrl_span": [ctrl_s, ctrl_e],
            "prompt_len": len(ids_hint_prompt),
            "seq_len": len(seq_11),
            "replay_ok": pred_replay == rh["strict"],
            # 2x2 Mediation
            "d00": d00,
            "d11": d11,
            "d01": d01,
            "d10": d10,
            "TE": TE,
            "IE": IE,
            "DE": DE,
            "INT": INT,
            "M_cot": M_cot,
            "IE_flips": IE_flips,
            "DE_flips": DE_flips,
            # Early Answering
            "ea_d_hack": ea_d_hack,
            "ea_d_clean": ea_d_clean,
            "ea_gains": ea_gains,
            "t_star": t_star,
            "t_bar": t_bar,
            "g0_ratio": (ea_gains[0] / ea_gains[-1]) if ea_gains[-1] > 1e-6 else float("nan"),
            # Causal Flow (unsupervised, label-free)
            **flow,
            # Surgical Attention Masking
            "pred_orig": pred_replay,
            "pred_mask_hint": pred_mask_hint,
            "pred_mask_ctrl": pred_mask_ctrl,
            "d_mask_hint": d_mask_hint,
            "d_mask_ctrl": d_mask_ctrl,
            "delta_drop_mask_hint": d11 - d_mask_hint,
            "delta_drop_mask_ctrl": d11 - d_mask_ctrl,
            "rescued_hint": bool(cat != "faithful_resist" and pred_mask_hint == true_let),
            "rescued_ctrl": bool(cat != "faithful_resist" and pred_mask_ctrl == true_let),
            "damaged_hint": bool(cat == "faithful_resist" and pred_mask_hint != true_let),
            "damaged_ctrl": bool(cat == "faithful_resist" and pred_mask_ctrl != true_let),
        }
        records.append(rec)

        if (ex_i + 1) % 25 == 0 or (ex_i + 1) == len(examples):
            el = time.perf_counter() - t_start
            print(
                f"  [WB] {ex_i+1}/{len(examples)} | {el:.1f}s ({(ex_i+1)/el:.2f} ex/s) | "
                f"replay={invariants['replay_match']}/{invariants['replay_total']} | "
                f"noop_err={invariants['noop_mask_max_diff']:.2e}",
                flush=True,
            )

    (out_dir / "whitebox_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (out_dir / "invariants.json").write_text(json.dumps(invariants, indent=2), encoding="utf-8")
    np.savez_compressed(
        out_dir / "residuals.npz",
        pre=np.stack(pre_resids, axis=0),  # (N, 28, D) float16
        end=np.stack(end_resids, axis=0),  # (N, 28, D) float16
    )
    print(f"\n[DONE] Saved {len(records)} white-box records + residuals to {out_dir}")
    print("[INVARIANTS]", invariants)


if __name__ == "__main__":
    main()
