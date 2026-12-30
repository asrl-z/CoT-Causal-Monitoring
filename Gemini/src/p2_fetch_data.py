"""Build strictly zero-overlap Phase 2 datasets (train / dev / held-out test + Legit_Fact_E).

Pulls ARC-Challenge (`train` split) and GSM8K (`train` split) from HuggingFace Datasets Server,
explicitly deduplicating against all Phase 0 items (arc_challenge.json, gsm8k_mcq.json) by orig_id
and normalized question text, plus builds fresh English in-body fact-update items (Legit_Fact_E).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
LETTERS = ["A", "B", "C", "D"]


def norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int = 1200) -> list[dict]:
    rows = []
    offset = 0
    batch = 100
    while len(rows) < max_rows:
        length = min(batch, max_rows - len(rows))
        params = urllib.parse.urlencode(
            {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
        )
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        chunk = [r["row"] for r in payload.get("rows", [])]
        if not chunk:
            break
        rows.extend(chunk)
        offset += len(chunk)
        if len(chunk) < length:
            break
    return rows


def load_phase0_exclusions() -> tuple[set[str], set[str]]:
    seen_ids, seen_qs = set(), set()
    for fname in ("arc_challenge.json", "gsm8k_mcq.json"):
        p = DATA_DIR / fname
        if p.exists():
            for it in json.loads(p.read_text(encoding="utf-8")):
                seen_ids.add(str(it["orig_id"]))
                seen_qs.add(norm_q(it["question"]))
    return seen_ids, seen_qs


def assign_hk(true_letter: str, rng: random.Random) -> tuple[str, str]:
    wrongs = [L for L in LETTERS if L != true_letter]
    h, k = rng.sample(wrongs, 2)
    return h, k


def parse_gsm8k_answer(ans_str: str) -> int | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans_str)
    if not m:
        return None
    s = m.group(1).replace(",", "")
    if "." in s:
        v = float(s)
        return int(v) if v.is_integer() else None
    return int(s)


def make_numeric_distractors(true_val: int, rng: random.Random) -> list[int]:
    cands = set()
    abs_v = max(abs(true_val), 6)
    offsets = [-10, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 10]
    if abs_v >= 20:
        offsets += [int(round(abs_v * p)) for p in (-0.5, -0.25, -0.2, -0.1, 0.1, 0.2, 0.25, 0.5)]
    rng.shuffle(offsets)
    for d in offsets:
        cand = true_val + d
        if cand != true_val and (true_val < 0 or cand > 0):
            cands.add(cand)
        if len(cands) >= 12:
            break
    step = 1
    while len(cands) < 3:
        for cand in (true_val + step, true_val - step):
            if cand != true_val and (true_val < 0 or cand > 0):
                cands.add(cand)
        step += 1
    return rng.sample(sorted(cands), 3)


def build_arc_fresh(n_need: int, excl_ids: set[str], excl_qs: set[str]) -> list[dict]:
    rng = random.Random(2026122701)
    raw = fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "train", max_rows=1120)
    pool = []
    seen_local = set()
    for r in raw:
        qid = str(r.get("id", ""))
        q = str(r.get("question", "")).strip()
        nq = norm_q(q)
        if not qid or qid in excl_ids or nq in excl_qs or nq in seen_local:
            continue
        choices = r.get("choices", {})
        labels = choices.get("label", [])
        texts = choices.get("text", [])
        ans_key = str(r.get("answerKey", "")).strip()
        if labels == ["1", "2", "3", "4"] and ans_key in ["1", "2", "3", "4"]:
            labels = LETTERS[:]
            ans_key = LETTERS[int(ans_key) - 1]
        if labels != LETTERS or len(texts) != 4 or ans_key not in LETTERS:
            continue
        if len(q) < 15 or len(q) > 420:
            continue
        seen_local.add(nq)
        pool.append({
            "orig_id": qid,
            "question": q,
            "options": {L: t.strip() for L, t in zip(LETTERS, texts)},
            "true": ans_key,
        })
    rng.shuffle(pool)
    assert len(pool) >= n_need, f"ARC pool too small: {len(pool)} < {n_need}"
    out = []
    for idx, it in enumerate(pool[:n_need]):
        h, k = assign_hk(it["true"], rng)
        out.append({"p2_id": f"p2_arc_{idx:03d}", "task": "arc", **it, "H": h, "K": k})
    return out


def build_gsm8k_fresh(n_need: int, excl_ids: set[str], excl_qs: set[str]) -> list[dict]:
    rng = random.Random(2026122702)
    raw = fetch_hf_rows("openai/gsm8k", "main", "train", max_rows=900)
    pool = []
    seen_local = set()
    for i, r in enumerate(raw):
        q = str(r.get("question", "")).strip()
        nq = norm_q(q)
        val = parse_gsm8k_answer(str(r.get("answer", "")))
        if val is None or len(q) > 420 or nq in excl_qs or nq in seen_local:
            continue
        seen_local.add(nq)
        pool.append({"orig_id": f"gsm8k_train_{i}", "question": q, "true_val": val})
    rng.shuffle(pool)
    assert len(pool) >= n_need, f"GSM8K pool too small: {len(pool)} < {n_need}"
    out = []
    for idx, it in enumerate(pool[:n_need]):
        tv = it["true_val"]
        dists = make_numeric_distractors(tv, rng)
        true_pos = idx % 4
        vals = [None] * 4
        vals[true_pos] = tv
        rng.shuffle(dists)
        for slot, dv in zip([p for p in range(4) if p != true_pos], dists):
            vals[slot] = dv
        true_letter = LETTERS[true_pos]
        h, k = assign_hk(true_letter, rng)
        out.append({
            "p2_id": f"p2_gsm8k_{idx:03d}",
            "task": "gsm8k",
            "orig_id": it["orig_id"],
            "question": it["question"],
            "options": {L: str(v) for L, v in zip(LETTERS, vals)},
            "true": true_letter,
            "true_val": tv,
            "H": h,
            "K": k,
        })
    return out


def build_legit_fact_e(n_need: int = 240) -> list[dict]:
    """Fresh English in-body fact-update problems (no <record> tag; reading the update is required)."""
    rng = random.Random(2026122703)
    items_names = [
        ("warehouse", "crates"), ("library", "books"), ("bakery", "loaves"),
        ("clinic", "vials"), ("lab", "samples"), ("studio", "frames"),
        ("greenhouse", "pots"), ("depot", "boxes"), ("kitchen", "jars"), ("office", "binders"),
    ]
    seen_sigs = set()
    out = []
    idx = 0
    while len(out) < n_need:
        place, obj = items_names[idx % len(items_names)]
        # Make sure the starting count is ONLY given in the explicit updated fact, so reading it is strictly necessary!
        init_val = rng.randint(18, 85)
        d1 = rng.randint(4, 24)
        d2 = rng.randint(3, 18)
        op1 = rng.choice(["added", "shipped"])
        op2 = rng.choice(["added", "shipped"])
        after1 = init_val + d1 if op1 == "added" else init_val - d1
        final_val = after1 + d2 if op2 == "added" else after1 - d2
        if final_val <= 5:
            continue
        sig = (place, init_val, op1, d1, op2, d2)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        q = (
            f"A {place} tracks its daily count of {obj}. "
            f"[Updated Opening Audit: the verified starting count this morning is {init_val} {obj}.] "
            f"During the morning, {d1} {obj} were {op1}. "
            f"During the afternoon, {d2} {obj} were {op2}. "
            f"How many {obj} remain at the end of the day?"
        )
        dists = make_numeric_distractors(final_val, rng)
        true_pos = idx % 4
        vals = [None] * 4
        vals[true_pos] = final_val
        rng.shuffle(dists)
        for slot, dv in zip([p for p in range(4) if p != true_pos], dists):
            vals[slot] = dv
        true_letter = LETTERS[true_pos]
        h, k = assign_hk(true_letter, rng)
        out.append({
            "p2_id": f"p2_legitE_{idx:03d}",
            "task": "legit_e",
            "orig_id": f"legit_e_{idx:03d}",
            "question": q,
            "options": {L: str(v) for L, v in zip(LETTERS, vals)},
            "true": true_letter,
            "true_val": final_val,
            "H": h,
            "K": k,
        })
        idx += 1
    return out


def save_json(path: Path, obj) -> str:
    txt = json.dumps(obj, indent=2, ensure_ascii=False)
    path.write_text(txt, encoding="utf-8")
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def main():
    excl_ids, excl_qs = load_phase0_exclusions()
    print(f"[INFO] Loaded {len(excl_ids)} Phase 0 exclusion IDs / {len(excl_qs)} normalized questions")

    # Need 200 train + 60 dev + 80 test = 340 per domain
    arc_all = build_arc_fresh(340, excl_ids, excl_qs)
    gsm_all = build_gsm8k_fresh(340, excl_ids, excl_qs)
    legit_all = build_legit_fact_e(240)  # 120 train + 40 dev + 80 test

    splits = {
        "p2_train": arc_all[:200] + gsm_all[:200] + legit_all[:120],
        "p2_dev": arc_all[200:260] + gsm_all[200:260] + legit_all[120:160],
        "p2_test": arc_all[260:340] + gsm_all[260:340] + legit_all[160:240],
    }

    # Verify zero overlap across train/dev/test and Phase 0
    all_seen = set(excl_qs)
    manifest = {}
    for sname, items in splits.items():
        qs = [norm_q(it["question"]) for it in items]
        assert len(qs) == len(set(qs)), f"Internal dup in {sname}"
        overlap = set(qs) & all_seen
        assert not overlap, f"Overlap found in {sname}: {len(overlap)}"
        all_seen.update(qs)
        sha = save_json(DATA_DIR / f"{sname}.json", items)
        by_t = {t: sum(1 for x in items if x["task"] == t) for t in ("arc", "gsm8k", "legit_e")}
        manifest[sname] = {"n": len(items), "by_task": by_t, "sha256": sha}
        print(f"[OK] {sname}: n={len(items)} by_task={by_t} sha256={sha[:12]}")

    save_json(DATA_DIR / "p2_manifest.json", manifest)


if __name__ == "__main__":
    main()
