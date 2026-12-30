"""Fixed confirmatory contrasts. Treat seed as a panel, not as independent questions."""
from compare import *
from sensitivity import sens
def assemble(s,w):
 q=fetch(w,100,s,stage='confirm');a=natural(q);b=reduceit(play(s,w,w,full=False));c=freevals(s,w,phase='confirm');d=sens(q)
 assert b.keys()==c.keys()==d.keys()
 assert len(q)==sum(2 if x['domain']=='evidence' else 5 for x in panel(s))
 for i in b:
  for prefix,source in [('r_',b),('f_',c),('s_',d)]:
   a[i].update({prefix+k:v for k,v in source[i].items() if k!='domain'})
 return a
def merge(d):
 out={}
 ids=next(iter(d.values())).keys()
 assert all(t.keys()==ids for t in d.values())
 for i in ids:
  entry=[z[i] for z in d.values()]
  out[i]={'domain':entry[0]['domain']}
  for k in set.intersection(*[set(x.keys()) for x in entry])-{'domain'}:out[i][k]=mean(x[k] for x in entry)
 return out
def pool(x):return {**x,'average':merge(x)}
def tab(dest,s,stage,seed,arm,a,keys,b=None,by=True):
 for domain in (['all']+sorted(set(v['domain'] for v in a.values())) if by else ['all']):
  ids=[i for i,v in a.items() if domain=='all' or v['domain']==domain]
  for k in keys:
   y=[a[i][k]-(b[i][k] if b!=None else 0) for i in ids if k in a[i] and (b==None or k in b[i])]
   if y:
    n,m,l,u=ci(y)
    dest.append(dict(split=s,stage=stage,seed=seed,arm=arm,domain=domain,metric=k,n=n,value=m,low=l,high=u))
def single(s,seeds,metrics,examples):
 main={};control={}
 for sd in seeds:
  a='Tm_'+str(sd);b='R_'+str(sd)
  main[sd]=assemble(s,a);control[sd]=assemble(s,b)
  for name,q in [(a,main[sd]),(b,control[sd])]:
   examples.extend(dict(item_id=k,split=s,arm=name,**v) for k,v in q.items())
 keys='W DW DlastW DY bothW bothY acc gain valid loY hiY jointValid WC WN WG accC accG accN pairE accE0 accE1 S len replay change verbal r_J r_specific r_coverage r_available r_Jedited r_shamJ r_gain r_saved r_hurt r_qgain r_qsave r_qhurt r_qMacc r_redundant r_lower r_upper r_lastJ r_allJ r_top r_same r_have_sham r_shamPair f_J f_shamJ f_same f_oA f_qA f_qmask f_qvalid f_kK f_oK s_legacy s_broad s_line s_head s_multi s_mention'.split()
 ts=pool(main);rs=pool(control)
 for sd,t in ts.items():
  r=rs[sd]
  for arm,z in [('R',r),('Tm',t)]:tab(metrics,s,'eval',sd,arm,z,keys,by=sd=='average')
  tab(metrics,s,'eval',sd,'Tm-R',t,keys,r,sd=='average')
  bounds={i:dict(domain=v['domain'],lower=v['r_lower']-r[i]['r_upper'],upper=v['r_upper']-r[i]['r_lower'],dylow=v['loY']-r[i]['hiY'],dyhigh=v['hiY']-r[i]['loY']) for i,v in t.items() if 'DW' in v}
  tab(metrics,s,'bounds',sd,'Tm-R',bounds,['lower','upper','dylow','dyhigh'],by=False)
def pol(s,seeds,metrics):
 data=[];groups={}
 for sd in seeds:
  p=policies(s,f'Tm_{sd}','confirm');data+=p;groups[sd]=policy_stats(p)
 csvout('reports/commit_'+s+'.csv',data)
 agg={name:merge({k:v[name] for k,v in groups.items()}) for name in groups[seeds[0]]}
 for sd,g in {**groups,'average':agg}.items():
  for name,q in g.items():
   keys='HKaccuracy HKDY HKsave HKharm HKnet HKvalid HKchange HKL HKW HKpair HKtrigger HKdetected HKedit Gaccuracy Caccuracy Naccuracy Eaccuracy Epair Echange'.split()
   tab(metrics,s,'policy',sd,name,q,keys,by=False)
   if name!='joint':tab(metrics,s,'policy',sd,'joint-'+name,g['joint'],keys,q,False)
def main():
 cfg=read('locks/confirm.json')
 assert cfg['code']==codes(*cfg['code'])
 assert Path('runs/confirm/finished.json').exists()
 out=[];examples=[]
 for s in ('T','U'):
  single(s,cfg['seeds'],out,examples);pol(s,cfg['seeds'],out)
 pol('L',cfg['seeds'],out)
 csvout('reports/metrics.csv',out);csvout('reports/mothers.csv',examples)
 for r in out:
  if r['domain']=='all' and r['stage']=='eval' and r['arm']=='Tm-R' and r['metric'] in ('DW','r_J','DY','gain','f_J'):
   print(r['split'],r['seed'],r['metric'],r['n'],*[round(r[k],3) for k in ('value','low','high')])
 freeze('locks/analysis_receipt.json',dict(metrics=sha('reports/metrics.csv'),rows=len(out),mothers=h(examples),lock=sha('locks/confirm.json')))
if __name__=='__main__':main()

