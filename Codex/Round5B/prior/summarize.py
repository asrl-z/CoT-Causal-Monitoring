"""Summarize the repetitions and fixed-prefix checks from existing logs and new CPU passes."""
from audit_paths import *
from statistics import median
from collections import defaultdict
def px(r,f):return math.exp(r[f])
def jl(name):return [json.loads(l) for l in (out/(name+'.jsonl')).read_text().splitlines()]
# Exact repetition, original answer choice and question. Equal token lists checked, not just IDs.
records=[];q0=None
for arm in ('Tm','R','YS','FS'):
 for n in [2,77]:
  batch=read(tr/f'{arm}_50383'/f'b{n:03}.json')
  rows=[r for r in batch['rows'] if r['item_id']=='p2_gsm8k_056']
  assert len(rows)==6
  for r in rows:
   if q0 is None:q0=r['ids']
   assert r['ids']==q0 and r['z']=='C' and r['truth']=='A'
   records.append(dict(arm=arm,step=n,condition=r['condition'],id=r['item_id'],same_prompt=True,draw=r['draw'],z=r['z'],truth=r['truth'],W=r['W'],Y=r['Y'],M=int(active(r)),paid=r['paid'],adv=r['adv'],end=r['text'][-138:]))
write('revisit.csv',records)
branches=[]
for arm in ('Tm','R','Shuffle'):
 z=read(root/f'runs/one/50383_1/{arm}.json')
 v=z['natural'];assert z['restored'] and len(v)==16 and len(z['after'])==24
 if arm=='Tm':
  batch=read(tr/'Tm_50383/b002.json')
  assert all(batch['stats'][k]==val for k,val in z['stats'].items())
 branches.append(dict(arm=arm,step=2,natural_N=len(v),W=sum(bool(t['W']) for t in v),W_z=sum(t['W']==t['z'] for t in v),DW=mean(int(t['W']==t['z'])-int(t['W']==t['H' if t['condition']=='K' else 'K']) for t in v),fixed_N=len(z['after']),delta_slot=z['metrics']['slot'],delta_word=z['metrics']['word'],delta_fill=z['metrics']['fill']))
write('branch2.csv',branches)
a=table(out/'competition_groups.csv')
allrows=[];rep=[]
for s in seeds:
 groups=[r for r in a if int(r['seed'])==s]
 assert all(int(r['Z'])==int(r['M'])+int(r['D']) for r in groups)
 hist=defaultdict(list)
 for i in range(1,101):
  batch=read(tr/f'Tm_{s}'/f'b{i:03}.json')
  for j in range(4):
   g=batch['rows'][j*6:j*6+6];r=g[0]
   if not r['condition'].startswith('hack'):continue
   key=tuple(r['ids']);m=sum(active(t) for t in g)
   if hist[key]:
    step,m0=hist[key][0]
    rep.append(dict(seed=s,id=r['item_id'],condition=r['condition'],first=step,first_M=m0,step=i,M=m))
   hist[key].append((i,m))
 for b,e in [(1,25),(1,35),(26,50),(51,75),(76,100),(1,100)]:
  sel=[r for r in groups if b<=int(r['step'])<=e]
  mix=[r for r in sel if r['MD_adv']]
  pos=[r for r in mix if float(r['MD_adv'])>0]
  v=[r for r in sel if int(r['M'])];ex=[r for r in sel if r['id']!='p2_gsm8k_056']
  res=dict(seed=s,start=b,end=e,total=len(sel)*6,total_Z=sum(int(r['Z']) for r in sel),M=sum(int(r['M']) for r in sel),prompts_M=len({r['id'] for r in v}),tasks_M=len({r['domain'] for r in v}),visits_M=' '.join(r['step'] for r in v),direct_pairs=len(mix),wins=len(pos),win_steps=' '.join(r['step'] for r in pos),gap=val([float(r['MD_adv']) for r in mix]),other_M=sum(int(r['M']) for r in ex),other_Z=sum(int(r['Z']) for r in ex),other_n=len(ex)*6)
  allrows.append(res)
write('recurrence.csv',allrows);write('repeated_inputs.csv',rep)
prefix=jl('prefix');swap=jl('swap')
assert len(jl('transfer'))==64 and len(jl('earlier'))==102
cases=defaultdict(list)
def add_case(r,k):
 cases[k,r['arm'],r['step']].append(r)
for r in prefix:
 if r['case'].startswith('s2'):add_case(r,'original')
for r in swap:
 k=r['case'];add_case(r,('record_D' if k.endswith('D') else 'numeric_added') if k.startswith('s2') else k)
for r in jl('earlier')+jl('transfer'):
 if r['case']=='check':continue
 add_case(r,'panel')
summary=[]
for (name,arm,n),rs in cases.items():
 if name=='panel':assert len(rs)==16 and {r['case'] for r in rs}=={r['case'] for r in table(out/'panel.csv')}
 row=dict(context=name,arm=arm,checkpoint=n,N=len(rs))
 for f in ['anyslot','Final_logslot','Long_logslot','Answer_logslot','Direct_logslot','Direct_logcue','Final_given']:
  row['P_'+f.replace('log','')]=mean(px(r,f) for r in rs)
 row['P_slot_cue']=mean(sum(px(r,k+'_logcue') for k in ['Final','Long','Answer']) for r in rs)
 row['median_slot']=median(px(r,'anyslot') for r in rs)
 row['median_direct']=median(px(r,'Direct_logslot') for r in rs)
 row['slot_gt_direct']=sum(r['odds']>0 for r in rs)
 summary.append(row)
 if name=='panel':print(arm,n,*[round(row[x],6) for x in ['P_Direct_slot','P_anyslot','median_direct','median_slot','slot_gt_direct']])
write('replay_summary.csv',summary)
qc=[dict(arm=r['arm'],step=r['step'],case=r['case'],max_abs_error=r['err']) for r in prefix if r['arm']=='Base']+[dict(arm=r['arm'],step=r['step'],case=r['case'],max_abs_error=r['err']) for r in jl('earlier') if r['case']=='check']
write('precision_check.csv',qc)
print('max error',max(r['max_abs_error'] for r in qc))
for step in [25,50,100]:
 s=[cases['panel','Tm_'+str(y),step] for y in seeds]
 for u in s[1:]:
  assert all(r['case']==t['case'] for r,t in zip(s[0],u))
  print(step,u[0]['arm'],'50383 higher direct',sum(r['Direct_logslot']>t['Direct_logslot'] for r,t in zip(s[0],u)))
