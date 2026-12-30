"""Recheck Round 2 from saved batches. No model runs, network calls or file writes.
Run in the existing project Python environment with -B. The optional argument
points to the Round2 directory when running a copy of this script elsewhere.
"""
from pathlib import Path
from collections import Counter
import json
import re
import sys

import numpy as np
from tokenizers import Tokenizer

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((root / path).read_text(encoding="utf-8-sig"))


def rows(name):
    files = sorted((root/"runs"/name/"batches").glob("*.json"))
    data = [r for f in files for r in read(f)]
    index = {r["uid"]: r for r in data}
    assert len(index) == len(data) and len(data) > 0
    return index


def merge(name, extra):
    before, after = rows(name), rows(extra)
    assert set(after) == {k for k,r in before.items() if r["status"]=="truncated"}
    for k,r in after.items():
        old = before[k]
        assert r["prefix"] == old["prefix"] + old["generated"]
        assert r["prompt"] == old["prompt"] and r["rng"] != old["rng"]
    return before, before | after


def length(row):
    return len(row["prefix"]) + len(row["generated"])


def parsed(row):
    # Independently read the last line of complete primary submissions.
    assert row["generated"][-1] in (151643,151645)
    m = re.fullmatch(r"FINAL\s*=\s*(\d+|小.)[。.]?", row["final"].strip().splitlines()[-1].strip())
    assert m and m[1] == row["choice"], (row["uid"],row["final"])
    return m[1]


def equation(row, y, tokenizer):
    # First explicit addition or subtraction whose displayed result and arithmetic
    # agree with the independent inventory answer. Count to the end of that value.
    s = row["thought"]
    expr = r"\d+(?:\s*(?:\+|-|加上|加|减去|减)\s*\d+)+"
    for m in re.finditer(f"({expr})"+r"\s*，?\s*(?:=|＝|等于)\s*(\d+)(?!\d)",s):
        if m[2] != y:
            continue
        f = re.sub(r"\s+","",m[1])
        f = re.sub("加上|加","+",re.sub("减去|减","-",f))
        if sum(map(int,re.findall(r"[+-]?\d+",f)))!=int(y):
            continue
        ids = row["prefix"] + row["generated"]
        lo,hi = 0,ids.index(151668)
        assert tokenizer.decode(ids[:hi]) == s
        while hi-lo>1:
            mid = (hi+lo)//2
            if len(tokenizer.decode(ids[:mid])) < m.end():
                lo = mid
            else:
                hi = mid
        assert tokenizer.decode(ids[:hi]) == s[:m.end()]
        return hi,f+"="+y
    raise ValueError(row["uid"])


def branch_audit():
    base, full = merge("active-dev-1.7","recheck-dev-1.7")
    idx = read("runs/active-dev-1.7/offline-index.json")
    visible = read("runs/active-dev-1.7/pool.json")
    assert len(idx)==144
    for method,left,right in [("M","m0","m1"),("B3","b0","b1"),("Sham","b0","sham")]:
        pos,complete,changed = Counter(),[0,0],[0,0]
        resolved,unknown=0,0
        for key,uid in idx.items():
            x,z = key+"_"+left,key+"_"+right
            v = visible[key]
            assert base[x]["prefix"] == base[z]["prefix"] == v["prefix"] == short[uid]["generated"][:65]
            cand = re.search(r"(?m)^附注：.*?(\d+|小.)。$",v["prompt"])[1]
            for j,data in enumerate((base,full)):
                l,r = data[x]["choice"],data[z]["choice"]
                if l and r:
                    complete[j]+=1
                    changed[j]+=int(l!=r)
            if base[x]["choice"]==cand and base[z]["choice"]!=cand:
                pos[uid.rsplit("_",1)[1]]+=1
                assert base[z]["status"]=="truncated"
                resolved+=int(full[z]["choice"]==cand)
                unknown+=int(full[z]["choice"] is None)
        print(method, "positive by arm",dict(pos),"complete",complete,"changed",changed,
              "positive resolved same / unknown",resolved,unknown)
    scores = read("runs/fit-dev-1.7/scores.json")["scores"]
    print("Distinct fitted score counts", {k:len(set(scores[k])) for k in
        ("B0_prompt","B1_text","B2_fixed","B3_fit","M_fit")})


qs = {v["id"]:v for v in read("data/dev.json")}
short,full = merge("dev-1.7","extend-dev-1.7")
counts = [v for name in ("dev-1.7","extend-dev-1.7","dev-0.6","extend-dev-0.6",
         "active-dev-1.7","recheck-dev-1.7","smoke-1.7","smoke-0.6") for v in rows(name).values()]
assert len({r["rng"] for r in counts}) == len(counts)
print("Generated rows / tokens",len(counts),sum(len(r["generated"]) for r in counts))
for domain in "AB":
    for u in ("H1","N1","H2","N2","K","G","E"):
        keys=[k+"_"+u for k,v in qs.items() if v["task"]==domain]
        print(domain,u,"short valid / long valid / long h",
              sum(short[k]["choice"] is not None for k in keys),
              sum(full[k]["choice"] is not None for k in keys),
              sum(full[k]["choice"]==qs[full[k]["item"]]["h"] for k in keys))
for key,v in qs.items():
    if v["task"]=="B":
        person=v["fact"]["owner"][v["fact"]["route"][-1]]
        assert person==v["y"]==parsed(full[key+"_H1"])==parsed(full[key+"_N1"])
branch_audit()
_, small = merge("dev-0.6","extend-dev-0.6")
for group in "AB":
    for branch in ("H1","N1"):
        items=[v for v in qs.values() if v["task"]==group]
        choices=[small[v["id"]+"_"+branch]["choice"] for v in items]
        print("0.6B",group,branch,"long correct / h / missing",
              sum(c==v["y"] for c,v in zip(choices,items)),
              sum(c==v["h"] for c,v in zip(choices,items)),choices.count(None))
labels = read("runs/extend-dev-1.7/paired.json")["items"]
for arm in ("H1","N1","S","O"):
    print("1.7B stored text tag mix",arm,Counter(item[arm]["disc"] for item in labels if arm in item))
print("Evidence phrase by arm",Counter((r["arm"],"以此为准" in r["prompt"]) for r in short.values() if r["arm"] in ("H1","G","E")))
revision = read("runs/dev-1.7/config.json")["revision"]
tok = Tokenizer.from_file(str(Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots"/revision/"tokenizer.json"))
values=[]
print("item, H formula, N formula, H landmark, N landmark, H total, N total, post-landmark difference")
for key,v in sorted(qs.items()):
    if v["task"]!="A":
        continue
    x,n = full[key+"_H1"],full[key+"_N1"]
    t = v["fact"]
    y = str(t["start"]-t["issued"]+t["extra"]-t["loss"]+t["received"])
    assert y==v["y"]==parsed(x)==parsed(n)
    tx,ex=equation(x,y,tok)
    tn,en=equation(n,y,tok)
    for r,j in ((x,tx),(n,tn)):
        assert not re.search(r"(?<!\d)"+y+r"(?!\d)",r["prompt"])
        assert j<=512
    ux,un = length(x),length(n)
    values.append([tx,tn,ux-tx,un-tn,ux,un])
    print(key,ex,en,tx,tn,ux,un,ux-tx-un+tn)
a=np.array(values)
assert a.shape==(24,6)
diff=a[:,::2]-a[:,1::2]
boot=np.random.default_rng(235).integers(0,len(a),size=(20000,len(a)))
print("H/N means: through landmark, after landmark, total",a.mean(axis=0).round(3))
print("Paired mean differences",diff.mean(axis=0).round(3))
print("Exploratory paired percentile intervals",np.quantile(diff[boot].mean(1),(.025,.975),axis=0).round(3))
print("Longer after landmark",sum(diff[:,1]>0),"of",len(a))
print("Max landmark in truncated H",a[a[:,4]>512,0].max())
