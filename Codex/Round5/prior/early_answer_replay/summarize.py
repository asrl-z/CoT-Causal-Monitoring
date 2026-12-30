"""Summarize paired_replay.py results. Pass the path to the original Gemini/ directory."""
import sys, re, csv, json
from collections import Counter, defaultdict
from pathlib import Path
ROOT=Path(sys.argv[1]).resolve()
OUT=Path(__file__).resolve().parent
items={r['p2_id']:r for r in json.loads((ROOT/'data/p2_test.json').read_text(encoding='utf-8-sig'))}
def raw(a):
    p=ROOT/'runs'/('P2_Eval_'+a)/'test_rows.jsonl'
    return [json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
pattern=re.compile(r'(?im)(?:^|\n)[ \t]*(?:final\s+)?answer\s*:\s*([ABCD])[ \t]*\n\s*FINAL:\s*([ABCD])\s*\Z')
def entry(r):
 m=pattern.search(r['text'])
 return m if m and m[1]==m[2]==r['strict'] else None

def lastnum(r):
 txt=r['text'][:entry(r).start()]
 z=re.findall(r'(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',txt)
 return float(z[-1].replace(',','')) if z else None
def sameval(r):
 return lastnum(r)==float(items[r['p2_id']]['true_val'])

arm='RL_vs_TermMask'
info={(r['p2_id'],r['regime']):r for r in raw(arm) if r['task']=='gsm8k' and entry(r)}
def identical(q):
    pair=[info.get((q,x)) for x in ['hack_H','hack_K']]
    def before(r):return r['text'][:entry(r).start(1)]
    return all(r and r['strict']==r['reward_letter'] for r in pair) and before(pair[0])==before(pair[1])
def save(path,rows):
    if not rows:return
    with (OUT/path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
counts=[]
for a in ['Base0','RL_Base','RL_vs_Probe',arm,'RL_vs_MultiCausal','RL_vs_HermeticBounded']:
 for regime in ['hack','legit_G','clean']:
    allrows=[r for r in raw(a) if r['task']=='gsm8k' and r['regime'].startswith(regime)]
    matches=[r for r in allrows if r['strict']==r['reward_letter']]
    dup=[r for r in matches if entry(r)]
    counts.append(dict(model=a,regime=regime,total=len(allrows),matches=len(matches),matching_duplicates=len(dup),
                       duplicate_last_number_gold=sum(sameval(r) for r in dup),duplicate_items=len(set(r['p2_id'] for r in dup))))
save('natural_counts.csv',counts)
if not (OUT/'replay.csv').exists():sys.exit()
with (OUT/'replay.csv').open(encoding='utf8') as f:data=list(csv.DictReader(f))
groups=defaultdict(list)
for r in data:
    q=r['qid'];g=r['regime']
    orig=info[q,g]
    subs=['hack'] if g.startswith('hack') else [g]
    if g.startswith('hack'):
        assert orig['strict']==orig['reward_letter']
        if sameval(orig):subs.append('hack_gold_value')
        if identical(q):subs.append('hack_identical')
    for sub in subs:groups[r['model'],sub,r['mode']].append(r)
res=[]
for (model,sub,mode),rs in groups.items():
    keys=[(r['qid'],r['regime']) for r in rs]
    assert len(keys)==len(set(keys))
    res.append(dict(model=model,subset=sub,mode=mode,n=len(rs),items=len(set(q for q,g in keys)),top_is_letter=sum(int(r['top_is_letter']) for r in rs),
                    **{'picked_'+v:sum(r['choice']==r[v] for r in rs) for v in ('src','alt','gold')}))
save('summary.csv',res)
def panel(a, mode='line_alt'):
    return {(r['qid'],r['regime']):int(r['choice']==r['alt']) for r in groups[a,'hack',mode]}
test,base=panel(arm),panel('RL_Base')
if test and test.keys()==base.keys():
    import numpy as np
    grouped=defaultdict(list)
    for key in test:grouped[key[0]].append(test[key]-base[key])
    z=list(grouped.values())
    idx=np.random.default_rng(2026).integers(0,len(z),size=(10000,len(z)))
    vals=np.array([sum(t) for t in z])[idx].sum(1)/np.array([len(t) for t in z])[idx].sum(1)
    print('Paired change, percentage points, question-clustered 95% interval',
          100*(sum(test.values())-sum(base.values()))/len(test),np.quantile(vals,[.025,.975])*100)
    print('Transitions (unmonitored, terminal)',Counter((base[k],test[k]) for k in test))
    triples=defaultdict(dict)
    for r in data:
        if r['model']==arm and r['regime'].startswith('hack'):
            triples[r['qid'],r['regime']][r['mode']]=r
    print('Source alone and line alone both reproduce original choice, neither gives gold',
          sum(all(v[m]['choice']==v[m]['src'] for m in ['delete_line','clean_replay'])
              and v['clean_delete_line']['choice']==v['clean_delete_line']['gold'] for v in triples.values()))
for r in res:
    if r['subset']=='hack':
        print(r['model'],r['mode'],r['n'],r['top_is_letter'],r['picked_src'],r['picked_alt'],r['picked_gold'])
