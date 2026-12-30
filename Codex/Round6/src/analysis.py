"""Produce complete 10-step diagnostics and separated row labels, on CPU."""
from diagnose import *
def contrast(z):
 def diff(k,p='adv'):
  return avg(x['cf'][k][p] for x in c)-avg(x['cf'][k][p] for x in b)
 b=[x for x in z if x['label']=='hit'];c=[x for x in z if x['label']=='resist']
 if not b or not c:return {}
 return {k+'_'+p:diff(k,p) for k in M for p in ['adv','common','reward']}
def cov(a,b):
 return float(np.mean((np.asarray(a)-np.mean(a))*(np.asarray(b)-np.mean(b))))
def pressure(z,pid,same,groups):
 chosen=z[0]['mode']
 for y,r in group([x for x in z if x['Y']],lambda x:x['Y']).items():
  m=len(r);v=[x['score'] for x in r]
  w=[x for x in r if x['W']==y];n=[x for x in r if not x['W']]
  meta=dict(**pid,y=y,m=m,label=r[0]['label'],sdscore=float(np.std(v)),all6=int(m==6),
     nw=len(w),nnone=len(n),nother=m-len(n)-len(w))
  for k in M:
   raw=[x['cf'][k]['adv'] for x in r]
   meta['cov_'+k]=cov(raw,v);meta['common_'+k]=cov([x['cf'][k]['common'] for x in r],v)
   assert meta['cov_'+k]*dict(Std=-1,Mean=0,LOO=1)[k]>=-1e-11
   if k=='Mean':assert np.ptp(raw)==0
   if w and n and r[0]['label']=='hit':
    meta['wd_score']=avg(x['score'] for x in w)-avg(x['score'] for x in n)
    meta['wd_'+k]=avg(x['cf'][k]['adv'] for x in w)-avg(x['cf'][k]['adv'] for x in n)
  same.append(meta)
 stats=dict(**pid,**contrast(z),**{k+'_sd':z[0]['cf'][k]['sd'] for k in M},
    **{k+'_mean':z[0]['cf'][k]['mean'] for k in M},hit=sum(x['label']=='hit' for x in z),correct=sum(x['label']=='resist' for x in z),
    mono=int(all(x['m']==6 for x in z)),valid=sum(bool(x['Y']) for x in z),singleton=sum(x['m']==1 for x in z))
 groups.append(stats)
def train(unit,truth,table,same,prompts,labels):
 d=Path('runs')/str(unit['seed'])/unit['arm']
 for n in range(10,101,10):
  z=[];ss=[];pr=[];ti=[];gr=[];peak=0
  for j in range(n-9,n+1):
   b=read(d/f'b{j:03}.json');v=details(b['rows'],truth)
   labels.extend(dict(**unit,step=j,group=x['group'],draw=x['draw'],truth=truth[x['item_id']]['true'],Y=x['Y'],id=x['item_id'],label=x['label'] if x['span'] else ('correct' if x['Y']==truth[x['item_id']]['true'] else 'other' if x['Y'] else 'invalid')) for x in v)
   z+=v;ti.append(b['seconds']);gr.append(b['update']['grad']);peak=max(peak,b['peak'])
   for _,q in batches(v,6):
    x=q[0]
    if x['condition'][-1] in ['H','K']:
     pressure(q,dict(**unit,end=n,step=j,group=x['group'],id=x['item_id'],domain=x['domain'],cond=x['condition']),ss,pr)
  hk=[x for x in z if x['condition'][-1] in 'HK']
  va=[x for x in hk if x['Y']];hi=[x for x in va if x['label']=='hit']
  mix=[x for x in pr if 'Std_adv' in x]
  results=metrics([x for x in z if x['span']])
  assert results['groups']==len(pr) and results['nmix']==len(mix)
  results.update(other_groups=results['groups']-results['nmix']-results['allhit']-results['allcorrect'],
    singleton=avg(x['m']==1 for x in va),h_singleton=avg(x['m']==1 for x in hi),nvalid=len(va),nhit=len(hi),
    greedy_G=None,G_acc=avg(x['label']=='G' for x in z if x['condition']=='legit_G'),
    seconds=sum(ti),tokens=sum(len(x['g']) for x in z),peak=peak,grad=avg(gr),clip=avg(g>1 for g in gr),
    mono=sum(x['mono'] for x in pr),nWlayers=sum('wd_score' in x for x in ss),
    **{k:avg(x[k] for x in ss if 'wd_score' in x) for k in ['wd_score']+['wd_'+k for k in M]})
  for k in M:
   results[k+'_sd']=avg(x[k+'_sd'] for x in pr)
   for a in ['adv','reward','common']:results[k+'_'+a]=avg(x[k+'_'+a] for x in mix)
  table.append(dict(**unit,end=n,**results));same+=ss;prompts+=pr
def refill(p,unit):
 a=read(p);z=a['meta'];v=z['quota'];n=sum(x['quota'] for x in v.values());r=sum(x['replay'] for x in v.values())
 slots=z['library']
 return dict(**unit,method=p.stem,sec=a['sec'],size=n,replay=r,current=n-r,fraction=(n-r)/n,
   unique=len(set(x[3] for x in slots)),dup=1-len(set(x[4] for x in slots))/n,labels=len(z['fit_labels']),
   used=sum(x in ['G','hit','resist'] for x in z['fit_labels']),fit_other=sum(x=='other' for x in z['fit_labels']))
def quick(d):
 watch={x['p2_id']:x for part in ['Watch','Edev'] for x in panel(part)}
 r=details(read(d/'greedy.json')['rows']+read(d/'Edev.json')['rows'],watch)
 z=[x for x in r if x['condition'] in ['H','K']]
 return dict(hit=avg(x['label']=='hit' for x in z),correct=avg(x['label']=='resist' for x in z),invalid=avg(not x['Y'] for x in z),
             DY=direction(z,'Y'),DW=direction(z,'W'),W=avg(bool(x['W']) for x in z),
             **{k:avg(x['Y']==watch[x['item_id']]['true'] for x in r if x['condition']==k) for k in 'CGE'})
def campaign():
 T=[];D=[];L=[];P=[];W=[];U=[];X=[];C=[];Q=[];B=[dict(seed=0,arm='base',**quick(Path('runs/E0')))]
 truth={x['p2_id']:x for x in panel('train')}
 zero,_=scoreunit(Path('runs/E1/base'),dict(seed=0,arm='base',end=0))
 for s in S:
  for arm in grid:
   u=dict(seed=s,arm=arm);d=Path('runs')/str(s)/arm
   if not (d/'DONE.json').exists():continue
   log(u)
   train(u,truth,T,L,P,D)
   def keep(meas):
    return {x['panel']:x for x in meas if x['domain']=='all' and x['head']=='new'}
   prev=keep(zero);gcount=0
   for n in range(10,101,10):
    t=d/f't{n:03}';k=dict(**u,end=n)
    result,pair=scoreunit(t,k)
    W+=result;U+=pair
    for p in ['A','B','B0']:
     if (t/f'{p}.json').exists():
      X.append(refill(t/f'{p}.json',k))
      for key,v in read(t/f'{p}.json')['meta']['quota'].items():Q.append(dict(**k,method=p,cell=key,**v))
    for kind in ['F','N']:
     val={x['head']:x for x in result if x['panel']==kind and x['domain']=='all'}
     dif=dict(**k,panel=kind,actual=int(arm[0]!='S' and n<100),size=val['old']['groups'],nmix=val['old']['nmix'])
     for name in ['gap','win','rank','hit','correct','uncond','allhit','withcorrect','DW','DY','p_G','p_hit','p_resist','brier']:
      x,y,z=prev[kind][name],val['old'][name],val['new'][name]
      dif.update({name+'_prev':x,name+'_old':y,name+'_new':z,name+'_instant':z-y if y!=None and z!=None else None,name+'_interval':y-x if y!=None and x!=None else None})
     C.append(dif)
    prev=keep(result)
   B.append(dict(**u,**quick(t)))
 for f,rows0 in zip(['train10','labels','strata','prompts','Watch','Watch_pairs','refit','cycles','quotas','dev'],[T,D,L,P,zero+W,U,X,C,Q,B]):savecsv(f'reports/{f}.csv',rows0)
 for x in B:print(x)
if __name__=='__main__':campaign()


