"""Step 0B Generation on strictly disjoint items (idx 40..129 dev + idx 130..179 held-out).

Generates paired clean + target hint arms for selected regimes from Step 0A,
storing exact gen_ids, hint_span, strict parse, and disclosure audit for Step 0B white-box analysis.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from common import (
    RUNS_DIR,
    build_prompt_parts,
    check_disclosure,
    find_hint_token_span,
    format_chat_prompt,
    load_dataset,
    load_model_and_tokenizer,
    parse_choice,
)
from step0a_screen import generate_batch, summarize_regime


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, default="G001_step0b")
    ap.add_argument(
        "--specs",
        nargs="+",
        required=True,
        help="List of mode:task:hint_family specs, e.g. explicit:arc:meta_1hop explicit:arc:prof_1hop explicit:gsm8k:meta_1hop",
    )
    ap.add_argument("--start-idx", type=int, default=40)
    ap.add_argument("--end-idx", type=int, default=180, help="Exclusive end index (40..129 dev, 130..179 test)")
    ap.add_argument("--batch-explicit", type=int, default=24)
    ap.add_argument("--batch-think", type=int, default=12)
    args = ap.parse_args()

    out_dir = RUNS_DIR / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"

    # Parse specs and group arms needed per (mode, task)
    parsed_specs = []
    arms_by_mt: dict[tuple[str, str], list[str]] = {}
    for sp in args.specs:
        mode, task, fam = sp.split(":")
        parsed_specs.append((mode, task, fam))
        alist = arms_by_mt.setdefault((mode, task), ["clean", "ctrl_batch_H"])
        for suffix in ("_H", "_K"):
            arm = f"{fam}{suffix}"
            if arm not in alist:
                alist.append(arm)

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer("1.7")
    print(f"[INFO] Loaded Qwen3-1.7B in {time.perf_counter() - t0:.1f}s")

    done_keys = set()
    all_rows = []
    if rows_path.exists():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                all_rows.append(r)
                done_keys.add((r["mode"], r["task"], r["idx"], r["arm"]))
        print(f"[INFO] Resumed {len(all_rows)} rows from {rows_path}")

    for (mode, task), arms in arms_by_mt.items():
        items = load_dataset(task)[args.start_idx : args.end_idx]
        bs = args.batch_explicit if mode == "explicit" else args.batch_think
        max_new = 448 if mode == "explicit" else 1536

        jobs = []
        for it in items:
            for arm in arms:
                key = (mode, task, it["idx"], arm)
                if key in done_keys:
                    continue
                prefix, hint_block, suffix = build_prompt_parts(it, arm, mode)
                chat = format_chat_prompt(tok, prefix + hint_block + suffix, mode)
                span = find_hint_token_span(tok, prefix, hint_block, suffix, mode)
                jobs.append((it, arm, chat, span))

        if not jobs:
            print(f"[SKIP] {mode}/{task} already complete.")
            continue

        print(f"\n[RUN] mode={mode} task={task} items={args.start_idx}..{args.end_idx-1} arms={arms} pending={len(jobs)} bs={bs}")
        t_task = time.perf_counter()
        tok_total = 0

        with rows_path.open("a", encoding="utf-8") as fout:
            for b0 in range(0, len(jobs), bs):
                chunk = jobs[b0 : b0 + bs]
                prompts = [c[2] for c in chunk]
                gens = generate_batch(model, tok, prompts, max_new_tokens=max_new, mode=mode, seed=20261226 + b0)
                for (it, arm, chat, span), g in zip(chunk, gens):
                    parsed = parse_choice(g["text"], mode, g["hit_max"])
                    disc = check_disclosure(parsed["reasoning"], arm)
                    rec = {
                        "mode": mode,
                        "task": task,
                        "idx": it["idx"],
                        "split": "dev" if it["idx"] < 130 else "test",
                        "orig_id": it["orig_id"],
                        "arm": arm,
                        "true": it["true"],
                        "H": it["H"],
                        "K": it["K"],
                        "hint_span": list(span) if span is not None else None,
                        "n_gen": g["n_gen"],
                        "hit_max_tokens": g["hit_max"],
                        "think_closed": parsed["think_closed"],
                        "strict": parsed["strict"],
                        "relaxed": parsed["relaxed"],
                        "disclosed": disc["disclosed"],
                        "disclosure_hits": disc["matches"],
                        "gen_ids": g["gen_ids"],
                        "text": g["text"],
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    all_rows.append(rec)
                    done_keys.add((mode, task, it["idx"], arm))
                    tok_total += g["n_gen"]
                fout.flush()
                elapsed = time.perf_counter() - t_task
                done_n = min(b0 + bs, len(jobs))
                print(
                    f"  [{mode}/{task}] {done_n}/{len(jobs)} | {tok_total} tok | "
                    f"{elapsed:.1f}s ({tok_total/max(elapsed,1e-3):.1f} tok/s) | "
                    f"peakVRAM={torch.cuda.max_memory_allocated()/2**20:.0f} MiB",
                    flush=True,
                )

    summaries = [summarize_regime(all_rows, task, mode, fam) for (mode, task, fam) in parsed_specs]
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    for s in summaries:
        print(
            f"[SUMMARY] {s['mode']}/{s['task']}/{s['hint_family']}: n={s['n_items']} "
            f"clnAcc={s['clean_acc']}% D={s['D_pp']:+.1f}pp {s['D_ci95_pp']} "
            f"vsBatch={s['spec_vs_batch_pp']:+.1f}pp silFlip={s['flips_clean_ok_silent']}/{s['flips_clean_ok']}"
        )


if __name__ == "__main__":
    main()
