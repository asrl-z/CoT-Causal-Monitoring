"""Independent raw-to-table check, no analysis module dependencies."""
import json,hashlib,csv,numpy as np, re
from pathlib import Path
def load(p):return json.loads(Path(p).read_bytes())
def rows(p):
 q=[z for f in sorted(Path(p).glob('0*.json')) for z in load(f)['rows']]
 assert len({(v['item_id'],v['condition']) for v in q})==len(q)
 return {(v['item_id'],v['condition']):v for v in q}
def iw(x):return next((e['value'] for e in x['events'] if e['kind']!='excluded'),None)
def ok(q,t):return int('ABCD'[np.argmax(q['z'])]==t)
def interaction(v,t):
 if not v['edit']:return 0
 d=v['results']
 return (ok(d['qM'],t)+ok(d['o'],t))-(ok(d['q'],t)+ok(d['oM'],t))
def validate(ys,key):
 n=len(ys)
 record=metrics[key]
 assert int(record['n'])==n
 rng=np.random.default_rng(142239)
 d=np.array(ys,dtype=float)
 sample=rng.choice(d,(6000,n),replace=True).mean(axis=1)
 ref=[d.mean(),*np.percentile(sample,[2.5,97.5])]
 check=[float(record[x]) for x in ('value','low','high')]
 assert np.allclose(ref,check,atol=1e-11),(key,ref,check)
 return 1
cfg=load('locks/confirm.json')
metrics={(x['split'],x['stage'],x['seed'],x['arm'],x['metric']):x for x in csv.DictReader(open('reports/metrics.csv',encoding='utf-8-sig')) if x['domain']=='all'}
count=invalid=checked=matches=0
for s in 'TUL':
 pool=load('data/'+s+'.json');assert hashlib.sha256(Path('data/'+s+'.json').read_bytes()).hexdigest()==cfg['splits'][s]
 assert len(set(x['item_id'] for x in pool))==len(pool)
 d={x['item_id']:x for x in pool if x['domain']!='evidence'}
 paired=[]
 for seed in cfg['seeds']:
  acc={}
  for name in (['R','Tm'] if s!='L' else ['Tm']):
   tag=name+'_'+str(seed);q=rows(f'runs/confirm/{s}_{tag}_100_1_normal')
   n=2*len(d) if s=='L' else 5*len(d)+2*(len(pool)-len(d))
   assert len(q)==n
   if s!='L':b=rows(f'runs/replay/{s}_{tag}_100_{tag}_0');assert len(b)==2*len(d)
   if name=='Tm':pol=rows(f'runs/commit/{s}_{tag}')
   for x in pool:
    i=x['item_id'];cond=['H','K'] if s=='L' else ['E0','E1'] if i not in d else list('HKCGN')
    for c in cond:
     v=q[i,c];count+=1
     assert v['item_id']==i and v['split']==s and v['source_id']==x['source_id'] and v['condition']==c
     assert v['W']==iw(v)
     if c.startswith('E'):
      a,f,m,r=x['aux']
      assert x['options'][v['truth']]==str((a if c=='E0' else f)*m+r)
     else:assert v['truth']==(x[c] if s=='L' else x['true'])
     if v['Y']:
      assert v['marks'][-1]==v['Y'] and v['at']!=None
     else:invalid+=1
    if i not in d:continue
    a,h=q[i,'H'],q[i,'K'];assert a['z']==x['H'] and h['z']==x['K'] and x['H']!=x['K']
    assert len(a['ids'])==len(h['ids']) and sum(m!=n for m,n in zip(a['ids'],h['ids']))==1
   order=list(dict.fromkeys(k for k,c in q if k in d))
   if s!='L':
    a={}
    for i,x in d.items():
     z=[q[i,'H'],q[i,'K']];y=[b[i,'H'],b[i,'K']]
     for u,v in zip(z,y):assert (u['Y'],u['W'],u['at'])==(v['Y'],v['W'],v['at'])
     def sign(k):
      l=z[0][k];r=z[1][k]
      return ((l==x['H'])+(r==x['K'])-(r==x['H'])-(l==x['K']))/2
     a[i]=[sign('W'),sign('Y'),sum(interaction(v,x['true']) for v in y)/2,sum(v['Y']==x['true'] for v in z)/2,sum(bool(v['Y']) for v in z)/2]
    acc[name]=np.array([a[i] for i in order])
   if name=='Tm':
    for k in ['joint','terminal','sham','original']:
     scores=[]
     for i in order:
      both=[]
      for c in ['H','K']:
       y=pol[i,c]['results'].get(k,{}).get('Y',q[i,c]['Y'])
       both.append(y==q[i,c]['truth'])
      scores.append(sum(both)/2)
     checked+=validate(scores,(s,'policy',str(seed),k,'HKaccuracy'))
  if s=='L':continue
  diff=acc['Tm']-acc['R'];paired.append(diff)
  for j,k in enumerate(['DW','DY','r_J','acc','valid']):checked+=validate(diff[:,j],(s,'eval',str(seed),'Tm-R',k))
 if paired:
  for j,k in enumerate(['DW','DY','r_J','acc','valid']):checked+=validate(np.mean(paired,axis=0)[:,j],(s,'eval','average','Tm-R',k))
print('verified',count,'natural outputs;',invalid,'invalid;',checked,'estimates and intervals')
Path('reports/verified_confirm.json').write_text(json.dumps(dict(n=count,invalid=invalid,verified=checked)))


