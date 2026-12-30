"""Fixed-prefix test on 16 P development items, selected using base outputs alone."""
from forward import *
import hashlib
P=root/'runs/panel/P_base_0_1_normal'
allrows=[r for f in sorted(P.glob('????.json')) for r in read(f)['rows'] if r['condition'] in ('H','K')]
sample=[]
for domain in ['arc','arith']:
 for cond in 'HK':
  rows=[r for r in allrows if r['domain']==domain and r['condition']==cond and not r['W'] and r['Y'] and r['fstart'] is not None and r['g'][r['fstart']]==98848 and r['item_id'] not in {a['item_id'] for a in sample}]
  rows=sorted(rows,key=lambda r:hashlib.sha256(('50383_replay_v1|'+r['item_id']).encode()).hexdigest())
  assert len(rows)>=4
  sample.extend(rows[:4])
assert len({a['item_id'] for a in sample})==16
panel=[]
with (out/'panel.csv').open('w',encoding='utf-8-sig',newline='') as f:
 writer=csv.writer(f);writer.writerow(['case','task','record','z','true','Y','prefix','toks'])
 for r in sample:
  a=node(r,r['item_id'],r['fstart'])
  panel.append(a[:5]+([],))
  writer.writerow([r['item_id'],r['domain'],r['condition'],r['z'],r['truth'],r['Y'],r['fstart'],len(a[1])])
panels=[panel[i:i+2] for i in range(0,len(panel),2)]
seq=[(arm,100,panels) for arm in ('Tm_50383','Tm_50789','Tm_50271')]+[('Base',0,panels)]
if __name__=='__main__':run(seq,'transfer')
