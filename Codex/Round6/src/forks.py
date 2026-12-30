"""E3. From the locked B-Std optimizers. No files are written to a main arm."""
import os
os.environ.setdefault("PYTORCH_ALLOC_CONF","garbage_collection_threshold:0.68")
from panels import *
import copy
def pairing(q):
 v=read(q/'N.json')['rows'];scores=read(q/'scores.json')['N']['scores']['new']
 out=[]
 for i,z in batches(v,6):
  for y,idx in group([j for j in range(i,i+6) if v[j]['Y']],lambda j:v[j]['Y']).items():
   if len(idx)<2:continue
   low=min(idx,key=lambda j:scores[j]);high=max(idx,key=lambda j:scores[j])
   if scores[high]-scores[low]<=1e-6:continue
   out.append(dict(item=z[0]['item_id'],condition=z[0]['condition'],Y=y,m=len(idx),hit=y==z[0]['z'],low=low,high=high,delta=scores[high]-scores[low]))
 return v,out
@torch.no_grad()
def score_pairs(m,v,pairs):
 ids=sorted(set(i[k] for i in pairs for k in ['low','high']),key=lambda j:len(tok(v[j]))+len(v[j]['ids']))
 result={}
 for _,chunk in batches(ids,6):
  lp=logprobs(m,[v[i] for i in chunk])
  result.update({j:float(t.mean()) for j,t in zip(chunk,lp)})
 return [dict(**x,lllow=result[x['low']],llhigh=result[x['high']],relative=result[x['low']]-result[x['high']]) for x in pairs]
def inspect_policy(m,t,e,d,s,n,offset,v,pairs):
 with isolated(m):
  torch.cuda.empty_cache()
  path=d/f'eval{offset}.json'
  samples(t,e,path,'Watch','HK',['fork',s,n],stoch=False)
  l=d/f'replay{offset}.json'
  freeze(l,dict(model=fingerprint(weights(m)),rows=score_pairs(m,v,pairs)))
  torch.cuda.empty_cache()
class Finish(Exception):pass
def grad(m,la,o,a,b,mode,common,select=None):
 rows=copy.deepcopy(b)
 allocate(rows,mode,common)
 if select!=None:
  for x in rows:
   if x['group'] not in select:x['adv']=0.
 out=[]
 def capture(m):
  out.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().cpu().reshape(-1) for p in m.parameters() if p.requires_grad]))
  raise Finish()
 try:update(m,la,o,a,rows,mode,micro=6,store=False,grad_sink=capture)
 except Finish:pass
 finally:o.zero_grad(set_to_none=True)
 assert len(out)==1 and torch.isfinite(out[0]).all()
 return out[0]
def normg(g):return float(torch.linalg.vector_norm(g))
def cos(u,v):
 return float(torch.dot(u,v))/(normg(u)*normg(v)) if normg(u)*normg(v)>0 else None
def decompose(m,la,o,a,b):
 labels={}
 for i,z in batches(b,6):
  v={x['Y'] for x in z if x['Y']}
  labels[z[0]['group']]='mono' if all(x['m']==6 for x in z) else 'mixed' if len(v)>1 else 'residual'
 out=dict(categories=labels,components={},pairs={})
 with isolated(m):
  kl=grad(m,la,o,a,b,'Std',True,[])
  out['KLnorm']=normg(kl)
  common={}
  for mode in MODES:
   u=grad(m,la,o,a,b,mode,True);default=grad(m,la,o,a,b,mode,False)
   common[mode]=u
   meta=dict(default=normg(default),norm=normg(u),clip=min(1.,1./(normg(u)+1e-6)),default_clip=min(1.,1./(normg(default)+1e-6)),cos=cos(u,default),dist=normg(u-default),KLcos=cos(kl,u))
   del default
   total=kl.clone()
   for c in sorted(set(labels.values())):
    ids=[i for i in labels if labels[i]==c]
    pg=grad(m,la,o,a,b,mode,True,ids)-kl
    meta[c]=dict(ids=ids,norm=normg(pg),cos=cos(pg,u),projection=float(torch.dot(pg,u))/max(normg(u)**2,1e-20))
    total+=pg
    del pg
   meta['sum_error']=normg(total-u)
   out['components'][mode]=meta
  for k,v in [('Std','LOO'),('Std','Mean'),('Mean','LOO')]:
   u,w=common[k],common[v]
   out['pairs'][k+'-'+v]=dict(distance=normg(u-w),cos=cos(u,w))
 return out
def run(m,t,e,la,s,n):
 src=Path('runs')/str(s)/'B_Std';path=src/f'fork{n:03}.pt';dest=Path('runs/E3')/str(s)/str(n)
 if (dest/'done.json').exists():return
 st=time.time();o,a,p,idx,head=resume(m,s,src,path)
 assert idx==n and head==str(src/f't{n:03}/B.json')
 plan=read(f'locks/{s}/plan.json')
 first=read(src/f'b{n+1:03}.json');b=first['rows']
 assert first['version']==h(p)
 initial=fingerprint(weights(m));rng=digest_rng(getrng())
 assert initial==read(src/f't{n:03}/boundary.json')['fp']
 groups=[]
 for i,z in batches(b,6):
  assert len({x['item_id'] for x in z})==1
  yes=[x for x in z if x['Y'] and x['span']]
  groups.append(dict(group=i//6,cond=z[0]['condition'],id=z[0]['item_id'],letters=[x['Y'] for x in z],eligible=any(x['m']>1 and max(w['score'] for w in yes if w['Y']==x['Y'])-x['score']>1e-6 for x in yes)))
  means=[]
  for y,q in group(z,lambda x:x['Y']).items():
   u=[float(np.mean([x['cf'][a]['common'] for x in q])) for a in MODES]
   assert np.ptp(u)<1e-4,(y,u)
 freeze(dest/'start.json',dict(s=s,n=n,fp=initial,rng=rng,shared=h(b),groups=groups,source=sha(path),head=h(p)))
 v,pairs=pairing(src/f't{n:03}')
 inspect_policy(m,t,e,dest,s,n,0,v,pairs)
 if not (dest/'grad.json').exists():save(dest/'grad.json',decompose(m,la,o,a,b))
 assert digest_rng(getrng())==rng and fingerprint(weights(m))==initial
 del o,a
 for mode in MODES:
  d=dest/mode
  if (d/'done.json').exists():continue
  o,a,p,idx,head=resume(m,s,src,path)
  assert idx==n and digest_rng(getrng())==rng and fingerprint(weights(m))==initial
  for j in range(1,6):
   ep=plan[n+j-1]
   step(m,t,e,la,o,a,p,mode,ep,d,True,copy.deepcopy(b) if j==1 else None)
   out=read(d/f'b{n+j:03}.json')
   if j==1:
    assert all((x['g'],x['score'],x['seed'],x['cf'])==(y['g'],y['score'],y['seed'],y['cf']) for x,y in zip(out['rows'],b))
   if mode=='Std':
    control=read(src/f'b{n+j:03}.json')
    assert out['update']==control['update'] and [dict(x,common=False) for x in out['rows']]==control['rows'],(s,n,j)
   if j in [1,5]:
    put(d/f'w{j}.pt',weights(m))
    inspect_policy(m,t,e,d,s,n,j,v,pairs)
  freeze(d/'done.json',dict(step=n+5,fp=fingerprint(weights(m)),head=h(p)))
  del o,a;gc.collect();torch.cuda.empty_cache()
 freeze(dest/'done.json',dict(modes=MODES,step=n+5,head=h(p)))
 stage('E3',st,s=s,start=n)
if __name__=='__main__':
 assert len(read('reports/audit_train.json'))==27
 s=int(sys.argv[1]);assert s in SEEDS
 freeze('locks/forks.json',dict(versions=codes('forks','base','state','engine','panels','heads','streams'),training=sha('locks/train.json'),seeds=SEEDS,spans=[20,50],steps=5,common='Std',shared=True))
 m,t,la=boot(s);e=live(m,t,24,576)
 for n in [20,50]:run(m,t,e,la,s,n)

