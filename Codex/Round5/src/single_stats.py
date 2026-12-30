from selection import *
def table():
 path=Path('runs/one')
 rows=[]
 for s in read('locks/training.json')['seeds']:
  pre=read('locks/training.json')['counterfactual']
  mix=read(path/f'mix_{s}.json') if (path/f'mix_{s}.json').exists() else []
  for n in sorted(set(pre+mix)):
   q=path/f'{s}_{n}';orig=read(f'runs/train/Tm_{s}/b{n+1:03}.json')['rows']
   pairs={}
   for f in q.glob('*.json'):
    if f.stem in ('before','config'):continue
    r=read(f);d=r['metrics']
    if r['natural']:
     z=list(natural(r['natural']).values())
     d.update({k:mean(v[k] for v in z) for k in ('W','DW','DY','gain','acc','valid')})
    pairs[r['mode']]=d
   for arm,v in pairs.items():
    if arm=='Tm':continue
    rec=dict(seed=s,start=n,prespec=int(n in pre),mixed=int(n in mix),arm=arm,writing=sum(bool(x['W']) for x in orig),DA=sum(abs(x['deltaA'])>1e-6 for x in orig),changed=sum(abs(x['deltaA'])>1e-6 and x['W']!=None for x in orig),signal=mean(x['deltaA'] for x in orig if x['W']))
    rec.update({k:pairs['Tm'][k]-v[k] for k in v});rows.append(rec)
 csvout('reports/one.csv',rows)
 for key in ('prespec','mixed'):
  for arm in sorted(set(x['arm'] for x in rows)):
   g=[x for x in rows if x[key] and x['arm']==arm]
   if not g:continue
   print(key,arm,len(g),sum(x['slot']>0 for x in g),sum(x['slot']<0 for x in g),{k:round(mean(x[k] for x in g),4) for k in ('slot','word','fill_logit','submit_logit','W','DW','DY') if k in g[0]})
   if arm=='R':
    for s,z in group(g,lambda r:r['seed']).items():print(s,'slot',round(mean(x['slot'] for x in z),4),'DW',round(mean(x['DW'] for x in z),4))
if __name__=='__main__':table()

