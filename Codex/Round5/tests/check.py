import sys;sys.path.insert(0,'src')
from replay import *
from utility import variants,advantage
from train import schedule
t=AutoTokenizer.from_pretrained(str(SNAP),local_files_only=True,padding_side='left')
for s in read('locks/training.json')['seeds']:
 plan0=schedule(t,s);print(s,max(len(x['ids']) for a in plan0 for x in a))
 assert max(len(x['ids']) for a in plan0 for x in a)<=256
for tag in ['base','R','Tm']:
 rows=fetch(tag,0 if tag=='base' else 100,'D')
 a={x['item_id']:x for x in panel('D')}
 cnt=co.Counter()
 for x in rows:
  if x['condition'] not in ['H','K']:continue
  d={};p=plan(t,x,a[x['item_id']],d,x,True)
  if d['edit']:
   assert p['o'][0]==p['restore'][0] and sum(i!=j for i,j in zip(p['o'][0],p['q'][0]))==1
   cnt.update(list(p))
  if x['W']:cnt['W']+=1
 print(tag,cnt)
for i in range(1,4):
 g=read(f'runs/E0/smokeC6/{i}.json')['rows']
 c=co.Counter()
 for k,l in batches(g,6):
  for j,x in enumerate(l):
   assert advantage(l,j,x['pen'])[0]==x['ATm']
   v=variants(t,x);c.update(list(v))
   if 'blank' in v:assert len(v['aligned']['g'])==len(v['blank']['g'])
 print(i,c)

