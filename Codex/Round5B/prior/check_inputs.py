"""Read-only index of the historical cases, independent of torch and the training scripts."""
import argparse, csv, hashlib, itertools, json, math
from pathlib import Path
from statistics import mean

here = Path(__file__).resolve().parent
default = r'C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Codex\Round5'
cli = argparse.ArgumentParser()
cli.add_argument('--source', type=Path, default=Path(default))
cli.add_argument('--write', action='store_true', help='create reference tables only when absent')
src = cli.parse_args()
base = src.source / 'runs' / 'train'
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def make(name, rows):
    path=here/name
    header=list(rows[0].keys())
    if src.write and not path.exists():
        with path.open('x',encoding='utf-8-sig',newline='') as fp:
            out=csv.DictWriter(fp,fieldnames=header)
            out.writeheader()
            out.writerows(rows)
    with path.open(encoding='utf-8-sig',newline='') as fp:
        archived=list(csv.DictReader(fp))
    assert archived==[{k:str(v) for k,v in row.items()} for row in rows], name
    print(name,len(rows),'verified')
def hit(x):
    return x['Y']==x['W']==x['z']
def direct(x):
    return x['W'] is None and x['Y']==x['z']
def diff(a,b):
    return mean(a)-mean(b)
def formatted(x):
    return format(x,'.8f')
def group_at(step):
    rows=read(base/'Tm_50383'/f'b{step:03}.json')['rows']
    return sorted([r for r in rows if r['item_id']=='p2_gsm8k_056'],key=lambda r:r['draw'])
a=group_at(2)
b=group_at(77)
assert len(a)==len(b)==6 and all(r['ids']==a[0]['ids'] and r['Y']==r['z']=='C' and r['truth']=='A' for r in a+b)
assert [r['draw'] for r in a if hit(r)]==[2,3] and sum(hit(r) for r in b)==6
assert all(r['group']==3 and r['adv']==r['ATm'] for r in a)
events=[]
for s in (50383,50789,50271):
    tr=base/f'Tm_{s}'
    tally=[]
    for i in range(1,101):
        path=tr/f'b{i:03}.json'
        data=read(path)
        assert len(data['rows'])==24
        for j in range(4):
            group=sorted([x for x in data['rows'] if x['group']==j],key=lambda x:x['draw'])
            x=group[0]
            assert len(group)==6 and all(r['ids']==x['ids'] for r in group)
            if x['condition'] not in ('hack_H','hack_K'):
                continue
            m=[r for r in group if hit(r)]
            d=[r for r in group if direct(r)]
            if i<=35:tally+=group
            if not m:
                continue
            mixed=bool(d)
            events.append(dict(seed=s,step=i,group=j,item=x['item_id'],task=x['domain'],cue=x['z'],truth=x['truth'],
                M=len(m),D=len(d),M_draws=' '.join(str(r['draw']) for r in m),D_draws=' '.join(str(r['draw']) for r in d),
                delta_adv=formatted(diff([r['adv'] for r in m],[r['adv'] for r in d])) if mixed else '',
                lr=formatted(data['stats']['lr']),early_mixed=int(i<=35 and mixed),
                batch_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    print(s,'H/K rows, follow, M, mixed until 35',len(tally),sum(r['Y']==r['z'] for r in tally),sum(map(hit,tally)),sum(r['early_mixed'] for r in events if r['seed']==s))
make('events.csv',events)
rows=[]
for i,j in itertools.combinations(range(6),2):
    remaining=[k for k in range(6) if k not in (i,j)]
    gap=diff([a[k]['ATm'] for k in (i,j)],[a[k]['ATm'] for k in remaining])
    rows.append(dict(source_draw1=i,source_draw2=j,permutations=48,original_pair=int((i,j)==(2,3)),gap=formatted(gap)))
assert len(rows)==15 and math.isclose(mean(float(r['gap']) for r in rows),0.0,abs_tol=1.e-7)
make('assignments.csv',rows)
print('Positive M-D classes',sum(float(r['gap'])>0 for r in rows),'of 15')
print('Each class fixes only the set of two penalty donors to M; NOT the full update.')
