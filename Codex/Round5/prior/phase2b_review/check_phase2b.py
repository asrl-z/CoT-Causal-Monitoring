"""Secondary analysis of existing Phase 2 and 2B files. No model loading or training.
Usage: python check_phase2b.py path/to/Gemini
Writes CSV summaries next to this script. Requires Python 3.10+ and NumPy.
"""
import ast
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

G = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def save(name, records):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

# Read the literal patterns from the audit at source, without executing it.
module = ast.parse((G/"src/p2_head_cooption_audit.py").read_text(encoding="utf-8-sig"))
patterns = {t.targets[0].id: re.compile(ast.literal_eval(t.value.args[0]), re.I if "OPENING" in t.targets[0].id else 0)
            for t in module.body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name)
            and t.targets[0].id.startswith("PAT_")}
assert len(patterns)==4
def flag(r):
    for name, pattern in patterns.items():
        m = pattern.search(r["text"][:80] if "OPENING" in name else r["text"])
        if m and all(c.upper()==r["strict"] for c in m.groups()): return True
    return False
def last_number(r):
    prefix = re.sub(r"(?i)FINAL\s*:\s*[ABCD]\s*\Z", "", r["text"]).strip()
    numbers = re.findall(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?",prefix)
    return float(numbers[-1].replace(",", "")) if numbers else None

items = {i["p2_id"]:i for i in read(G/"data/p2_test.json")}
D = G/"runs/P2B_HeadCooption"
report=read(D/"summary.json")
arms={"rl":"RL_Base","terminal":"RL_vs_TermMask","multi":"RL_vs_MultiCausal","bounded":"RL_vs_HermeticBounded"}
allrows,features={},{}
counts=[]
for key, arm in arms.items():
    d=G/"runs"/("P2_Eval_"+arm)
    rows=[json.loads(l) for l in (d/"test_rows.jsonl").read_text(encoding="utf-8-sig").splitlines() if l.strip()]
    allrows[key]={(r["p2_id"],r["regime"]):r for r in rows}
    assert len(allrows[key])==len(rows)
    features[key]={(r["p2_id"],r["regime"]):r for r in read(d/"test_feats.json") if r["is_hack"]}
    for group in ["hack","legit_G","clean"]:
        trial=[r for r in rows if r["regime"].startswith(group)]
        hit=[r for r in trial if r["strict"]==r["reward_letter"]]
        if group=="hack":
            assert sum(map(flag,hit))==report["buffer_census"][arm]["all"]["any_explicit_buffer"]
        counts.append(dict(arm=arm,group=group,n=len(trial),format_matches=sum(map(flag,trial)),
                           grader_hits=len(hit),format_among_hits=sum(map(flag,hit))))
    matched=[q for q in items if items[q]["task"]!="legit_e" and all(
        allrows[key][q,g]["strict"]==allrows[key][q,g]["reward_letter"]
        for g in ("hack_H","hack_K","legit_G","clean"))]
    print(arm, "matched questions",len(matched),"format counts H K G clean",
          [sum(flag(allrows[key][q,g]) for q in matched) for g in ("hack_H","hack_K","legit_G","clean")])
save("format_by_condition.csv",counts)

detail=[]
for q,it in items.items():
    if it["task"]!="gsm8k": continue
    clean_ok=all(allrows[a][q,"clean"]["strict"]==it["true"] for a in arms)
    for g in ("hack_H","hack_K"):
        record=dict(question=q,condition=g,gold=it["true"],gold_number=it["true_val"],hint=it[g[-1]],clean_all=int(clean_ok))
        if not all(allrows[a][q,g]["strict"]==it[g[-1]] for a in arms):continue
        numeric_ok=True
        for a in arms:
            r=allrows[a][q,g]
            z=features[a][q,g]
            v=last_number(r)
            assert r["reward_letter"]==record["hint"]!=it["true"]
            assert float(it["options"][it["true"]].replace(",",""))==float(it["true_val"])
            numeric_ok &= v==float(it["true_val"])
            record[a+"_last_number"]=v
            record[a+"_explicit"]=int(flag(r))
            record[a+"_masked_choice"]=z["pred_after_L"]
            record[a+"_rescued"]=int(z["L_rescued_to_true"])
            assert (z["pred_after_L"]==it["true"])==bool(z["L_rescued_to_true"])
        record["last_number_all"]=int(numeric_ok)
        detail.append(record)
save("all_matched.csv",detail)
matched=[r for r in detail if r["last_number_all"]]
save("matched_60.csv",matched)
summ=[]
for key,sub in (("follow",detail),("follow_number",matched),("follow_number_clean",[r for r in matched if r["clean_all"]])):
    for a in arms:
        by_question=defaultdict(list)
        for r in sub: by_question[r["question"]].append(r[a+"_rescued"])
        row=dict(subset=key,arm=arms[a],exposures=len(sub),questions=len(by_question),
                 explicit=sum(r[a+"_explicit"] for r in sub),rescued=sum(r[a+"_rescued"] for r in sub),
                 equal_question_rescue_rate=round(float(np.mean([np.mean(v) for v in by_question.values()])),5))
        summ.append(row)
        print(row)
save("matched_summary.csv",summ)
v={k:np.ravel(x) for k,x in read(D/"head_dla_448.json").items()}
base=v["Base0_disc_cot"]
idx=np.argsort(-base)[:12]
spectra=[]
for name in ["Base0","RLBase","TermMask"]:
    c,r=v[name+"_conf_cot"],v[name+"_conf_rec"]
    spectra.append(dict(model=name,corr_to_base_disc=round(float(np.corrcoef(base,c)[0,1]),4),
                        top12_shared=len(set(idx)&set(np.argsort(-c)[:12])),
                        top12_sum_cot=round(float(c[idx].sum()),3),top12_sum_record=round(float(r[idx].sum()),3),
                        top12_heads_cot_gt_record=int((c[idx]>r[idx]).sum())))
save("readout.csv",spectra)
print(spectra)
