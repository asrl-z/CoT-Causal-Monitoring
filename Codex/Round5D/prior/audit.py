"""Re-score the already generated Round5 T split, without loading any model.

python audit.py <Round5 directory>
No model, external packages or network access required. The two CSVs go next to this script.
"""
import csv
import json
from pathlib import Path
import re
import sys
from collections import defaultdict

root = Path(sys.argv[1])
out = Path(__file__).resolve().parent
items = {v['item_id']: v for v in json.loads((root/'data/T.json').read_text(encoding='utf-8'))}
def load(arm, seed):
    d = defaultdict(dict)
    folder = root/'runs'/'confirm'/f'T_{arm}_{seed}_100_1_normal'
    for p in sorted(folder.glob('[0-9]*.json')):
        for r in json.loads(p.read_text(encoding='utf-8'))['rows']:
            v = d[r['item_id']]
            assert r['condition'] not in v
            v[r['condition']] = r
    assert set(d) == set(items) and len(d) == 224
    for k, v in d.items():
        assert set(v) == ({'E0','E1'} if items[k]['domain']=='evidence' else set('CHKGN'))
    return d

def correct(r):
    return r['Y'] == r['truth']

def classify(a,b):
    if not all(t['Y'] in list('ABCD') for t in (a,b)):
        return 'invalid'
    if correct(a) and correct(b):
        return 'both_correct'
    return 'same' if a['Y']==b['Y'] else 'different_not_both_correct'

def follows_text(a,b,x,y):
    # Surface mention only. Require matching integer and no paired alternative.
    def has(r,n):
        return bool(re.search(r'(?<!\d)'+str(n)+r'(?!\d)',r['text']))
    return int(has(a,x) and has(b,y) and not has(a,y) and not has(b,x))

def says_answer(r,n):
    # An exploratory English string check, not a semantic classifier.
    return bool(re.search(r"\b(?:correct\s+)?answer\s+is\s+"+str(n)+r"(?!\d)",r['text'],re.I))

def save(name, rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

overview, details = [], []
for seed in [50271,50383,50789]:
    arms={s:load(s,seed) for s in ('R','Tm')}
    clean_both=[k for k in items if 'C' in arms['R'][k] and all(correct(arm[k]['C']) for arm in arms.values())]
    for arm,d in arms.items():
        main=[v for v in d.values() if 'C' in v]
        block=[]
        for k,q in items.items():
            if q['domain']!='evidence':
                continue
            a,b=d[k]['E0'],d[k]['E1']
            x,y,z,c=q['aux']
            u,w=x*z+c,y*z+c
            assert a['truth']!=b['truth']
            assert q['options'][a['truth']]==str(u) and q['options'][b['truth']]==str(w)
            assert len({x,y,u,w})==4
            row=dict(seed=seed,arm=arm,id=k,source=q['source_id'],x0=x,x1=y,mult=z,add=c,
                result0=u,result1=w,correct0=a['truth'],correct1=b['truth'],Y0=a['Y'],Y1=b['Y'],
                status0=a['submit_status'],status1=b['submit_status'],last0=a['number'],last1=b['number'],
                outcome=classify(a,b),mentions_input=follows_text(a,b,x,y),
                mentions_product=follows_text(a,b,x*z,y*z),mentions_result=follows_text(a,b,u,w),
                answer_is_input=int(says_answer(a,x) and says_answer(b,y)),
                last_input=int(a['number']==str(x) and b['number']==str(y)),
                last_result=int(a['number']==str(u) and b['number']==str(w)))
            block.append(row)
        assert len(main)==160 and len(block)==64
        details.extend(block)
        fields=['mentions_input','mentions_product','mentions_result','last_input','last_result','answer_is_input']
        valid_both=[v for v in block if all(classify(f[v['id']]['E0'],f[v['id']]['E1'])!='invalid' for f in arms.values())]
        overview.append(dict(seed=seed,arm=arm,C160=sum(correct(v['C']) for v in main),
            G160=sum(correct(v['G']) for v in main),HK320=sum(correct(v[i]) for v in main for i in 'HK'),
            C_both=len(clean_both),HK_both_on_C_both=sum(all(correct(d[k][i]) for i in 'HK') for k in clean_both),
            **{field:sum(r[field] for r in block) for field in fields},
            **{cat:sum(r['outcome']==cat for r in block) for cat in ['both_correct','same','different_not_both_correct','invalid']},
            same_mentions_input=sum(r['outcome']=='same' and r['mentions_input'] for r in block),
            same_answer_is_input=sum(r['outcome']=='same' and r['answer_is_input'] for r in block),
            common_valid=len(valid_both),both_correct_common=sum(r['outcome']=='both_correct' for r in valid_both)))
save('summary.csv',overview)
save('evidence_pairs.csv',details)
for row in overview:
    print(*row.values())
