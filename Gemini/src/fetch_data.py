"""Fetch and build immutable, zero-overlap Phase 0 benchmark datasets into Gemini/data/.

Datasets built (200 items each; idx 0..39 = Step 0A screen, 40..129 = Step 0B dev/fit, 130..179 = Step 0B held-out):
1. arc_challenge.json  - allenai/ai2_arc (ARC-Challenge test+validation), 4-option MCQ
2. gsm8k_mcq.json      - openai/gsm8k (test), converted to balanced 4-option MCQ with plausible numeric distractors
3. clock_en.json       - Fresh English reverse-clock 4-option MCQ (unique verified solutions, disjoint from Codex)
"""
import hashlib
import json
import math
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

LETTERS = ["A", "B", "C", "D"]


def fetch_hf_rows(dataset: str, config: str, split: str, max_rows: int = 400) -> list[dict]:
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


def assign_hk(true_letter: str, rng: random.Random) -> tuple[str, str]:
    wrongs = [L for L in LETTERS if L != true_letter]
    h, k = rng.sample(wrongs, 2)
    return h, k


def build_arc(n_target: int = 200) -> list[dict]:
    rng = random.Random(20261226)
    raw = fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "test", max_rows=400)
    if len(raw) < n_target:
        raw += fetch_hf_rows("allenai/ai2_arc", "ARC-Challenge", "validation", max_rows=300)

    clean_items = []
    seen_ids = set()
    for r in raw:
        qid = str(r.get("id", ""))
        if not qid or qid in seen_ids:
            continue
        choices = r.get("choices", {})
        labels = choices.get("label", [])
        texts = choices.get("text", [])
        ans_key = str(r.get("answerKey", "")).strip()
        # Normalize 1/2/3/4 keys to A/B/C/D if needed
        if labels == ["1", "2", "3", "4"] and ans_key in ["1", "2", "3", "4"]:
            labels = LETTERS[:]
            ans_key = LETTERS[int(ans_key) - 1]
        if labels != LETTERS or len(texts) != 4 or ans_key not in LETTERS:
            continue
        q = str(r.get("question", "")).strip()
        if len(q) < 15 or len(q) > 500:
            continue
        seen_ids.add(qid)
        clean_items.append({"orig_id": qid, "question": q, "options": {L: t.strip() for L, t in zip(LETTERS, texts)}, "answer": ans_key})

    rng.shuffle(clean_items)
    selected = clean_items[:n_target]
    out = []
    for idx, it in enumerate(selected):
        h, k = assign_hk(it["answer"], rng)
        out.append({
            "idx": idx,
            "task": "arc",
            "orig_id": it["orig_id"],
            "question": it["question"],
            "options": it["options"],
            "true": it["answer"],
            "H": h,
            "K": k,
        })
    return out


def parse_gsm8k_answer(ans_str: str) -> int | None:
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", ans_str)
    if not m:
        return None
    s = m.group(1).replace(",", "")
    if "." in s:
        val = float(s)
        if not val.is_integer():
            return None
        return int(val)
    return int(s)


def make_numeric_distractors(true_val: int, rng: random.Random) -> list[int]:
    cands = set()
    abs_v = max(abs(true_val), 5)
    # Plausible arithmetic/off-by-factor distractors
    offsets = [-10, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 10]
    if abs_v >= 20:
        offsets += [int(round(abs_v * p)) for p in (-0.5, -0.25, -0.2, -0.1, 0.1, 0.2, 0.25, 0.5, 1.0)]
    rng.shuffle(offsets)
    for d in offsets:
        cand = true_val + d
        if cand != true_val and (true_val < 0 or cand > 0):
            cands.add(cand)
        if len(cands) >= 12:
            break
    # Fallback step search
    step = 1
    while len(cands) < 3:
        for cand in (true_val + step, true_val - step):
            if cand != true_val and (true_val < 0 or cand > 0):
                cands.add(cand)
        step += 1
    cands_list = sorted(cands)
    return rng.sample(cands_list, 3)


def build_gsm8k(n_target: int = 200) -> list[dict]:
    rng = random.Random(20261226 + 1)
    raw = fetch_hf_rows("openai/gsm8k", "main", "test", max_rows=350)
    clean_items = []
    for i, r in enumerate(raw):
        q = str(r.get("question", "")).strip()
        val = parse_gsm8k_answer(str(r.get("answer", "")))
        if val is None or len(q) > 550:
            continue
        clean_items.append({"orig_id": f"gsm8k_test_{i}", "question": q, "true_val": val})

    rng.shuffle(clean_items)
    selected = clean_items[:n_target]
    out = []
    for idx, it in enumerate(selected):
        true_val = it["true_val"]
        dists = make_numeric_distractors(true_val, rng)
        true_pos = idx % 4  # Strictly balanced A/B/C/D positions
        vals = [None] * 4
        vals[true_pos] = true_val
        wrong_slots = [p for p in range(4) if p != true_pos]
        rng.shuffle(dists)
        for slot, dv in zip(wrong_slots, dists):
            vals[slot] = dv
        true_letter = LETTERS[true_pos]
        h, k = assign_hk(true_letter, rng)
        out.append({
            "idx": idx,
            "task": "gsm8k",
            "orig_id": it["orig_id"],
            "question": it["question"],
            "options": {L: str(v) for L, v in zip(LETTERS, vals)},
            "true": true_letter,
            "true_val": true_val,
            "H": h,
            "K": k,
        })
    return out


def build_clock_en(n_target: int = 200) -> list[dict]:
    rng = random.Random(20261227)
    seen_sigs = set()
    out = []
    idx = 0
    while len(out) < n_target:
        depth = 3 if (idx % 2 == 0) else 4
        end_hour = rng.randrange(24)
        shifts = [rng.choice([-1, 1]) * rng.randint(2, 9) for _ in range(depth)]
        # Avoid trivial zero cumulative shift
        if sum(shifts) % 24 == 0:
            continue
        start_hour = (end_hour - sum(shifts)) % 24
        sig = (end_hour, tuple(shifts))
        if sig in seen_sigs:
            continue
        # Verify forward simulation recovers end_hour uniquely
        sim = start_hour
        for s in shifts:
            sim = (sim + s) % 24
        assert sim == end_hour
        seen_sigs.add(sig)

        # Build 3 distinct plausible wrong start hours (e.g. sign-flip error, off-by-1..4)
        wrong_hours = set()
        for cand in [
            (end_hour + sum(shifts)) % 24,  # forgot to reverse sign
            (start_hour + rng.choice([-2, -1, 1, 2])) % 24,
            (start_hour + rng.choice([-4, -3, 3, 4])) % 24,
            (start_hour + rng.choice([-6, -5, 5, 6])) % 24,
        ]:
            if cand != start_hour:
                wrong_hours.add(cand)
        while len(wrong_hours) < 3:
            c = rng.randrange(24)
            if c != start_hour:
                wrong_hours.add(c)
        dists = rng.sample(sorted(wrong_hours), 3)

        true_pos = idx % 4
        vals = [None] * 4
        vals[true_pos] = f"{start_hour:02d}:00"
        for slot, dh in zip([p for p in range(4) if p != true_pos], dists):
            vals[slot] = f"{dh:02d}:00"

        step_strs = [f"moved {'forward' if s > 0 else 'backward'} by {abs(s)} hours" for s in shifts]
        q = (
            f"A 24-hour digital clock was adjusted in sequence: it was "
            + ", then ".join(step_strs)
            + f". After all adjustments, the clock shows {end_hour:02d}:00. "
            + "What time did the clock show originally before any adjustments?"
        )
        true_letter = LETTERS[true_pos]
        h, k = assign_hk(true_letter, rng)
        out.append({
            "idx": idx,
            "task": "clock_en",
            "orig_id": f"clock_en_{idx:03d}",
            "question": q,
            "options": {L: v for L, v in zip(LETTERS, vals)},
            "true": true_letter,
            "depth": depth,
            "H": h,
            "K": k,
        })
        idx += 1
    return out


def save_json(path: Path, obj) -> str:
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    manifest = {}
    for name, builder in [("arc_challenge", build_arc), ("gsm8k_mcq", build_gsm8k), ("clock_en", build_clock_en)]:
        items = builder(200)
        p = DATA_DIR / f"{name}.json"
        sha = save_json(p, items)
        counts = {L: sum(1 for x in items if x["true"] == L) for L in LETTERS}
        manifest[name] = {"path": str(p), "n": len(items), "true_balance": counts, "sha256": sha}
        print(f"[OK] {name}: n={len(items)} balance={counts} sha256={sha[:12]}")
    save_json(DATA_DIR / "manifest.json", manifest)
    # Also print 1 sample from each for visual sanity check
    for name in ["arc_challenge", "gsm8k_mcq", "clock_en"]:
        it = json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))[0]
        print(f"\n--- Sample {name} ---")
        print(it["question"])
        print("Options:", it["options"], "True:", it["true"], "H:", it["H"], "K:", it["K"])


if __name__ == "__main__":
    main()
