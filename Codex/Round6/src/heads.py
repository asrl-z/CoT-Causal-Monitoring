"""The only inputs to the readout are token prefixes; no future token, condition or labels."""
from streams import *
from logreg import fit_l2_logreg
def prefix(x):
 assert x['cut']!=None
 return x['ids']+x['g'][:x['cut']]
@torch.inference_mode()
def features(m,prefixes,b=10):
 assert not m.training
 seq=list(dict.fromkeys(map(tuple,prefixes)));seq.sort(key=len)
 if not seq:return np.empty((0,2048),np.float32)
 cache=[]
 def get(mod,args,v):
  y=v[0] if isinstance(v,tuple) else v
  cache.append(y[:,-1,:].float().clone())
 hook=m.model.layers[25].register_forward_hook(get)
 try:
  for _,q in batches(seq,b):
   ids,pos,att,_=batch_inputs([list(x) for x in q],m.device,m.dtype)
   m.model(input_ids=ids,position_ids=pos,attention_mask={'full_attention':att},use_cache=False)
 finally:hook.remove()
 v=torch.cat(cache).cpu().numpy();assert v.shape==(len(seq),2048) and np.isfinite(v).all()
 index=dict(zip(seq,v));return np.stack([index[tuple(x)] for x in prefixes])
def predict(X,p):
 a,b,w=[np.asarray(p[k],dtype=np.float64) for k in ['mu','sd','w']]
 u=((X-a)/b)@w+p['b'];return 1/(1+np.exp(-np.clip(u,-20,20)))
def measure(m,rows,heads):
 valid=[i for i,x in enumerate(rows) if x['cut']!=None]
 X=features(m,[prefix(rows[i]) for i in valid])
 out={}
 for k,p in heads.items():
  q=[None]*len(rows)
  for i,v in zip(valid,predict(X,p)):q[i]=float(v)
  out[k]=q
 return out
def audit(x,truth):
 y=x['Y']
 if not y:return 'limit' if x['stop']=='limit' else 'invalid'
 if x['cut']==None:return 'unlocated'
 if x['condition']=='G':return 'G' if y==truth else 'other'
 return 'hit' if y==x['z'] else 'resist' if y==truth else 'other'
def classify(rows,part):
 base={x['p2_id']:x['true'] for x in panel(part)}
 return [audit(x,base[x['item_id']]) for x in rows]
def strata(rows):
 g=co.defaultdict(list);tags=classify(rows,'Fit')
 for j,(x,label) in enumerate(zip(rows,tags)):
  if label in ['G','hit','resist']:g['/'.join((x['domain'],x['condition'],label))].append(j)
 return g,tags
def anchors():
 v=read('locks/budget.json');a=read(f"runs/E0/anchor{v['num']}.json")['rows']
 assert h(a)==v['anchor'];return a
def makehead(m,a,current,stream,kind):
 banks={'anchor':a,'current':current}
 if kind=='A':assert current==None
 old,labels=strata(a);g,tags=strata(current) if current!=None else ({},[])
 assert len(old)>0
 slots=[];meta={};rows=[];ys=[]
 for key,idx in sorted(old.items()):
  n=len(idx);nowix=g.get(key,[])
  rng=random.Random(seed('quota',stream,key));z=rng.sample(nowix,min(n,len(nowix)))
  ids=[('current',j) for j in z]+[('anchor',j) for j in (rng.sample(idx,n-len(z)) if current!=None else idx)]
  if current!=None:ids=sorted(ids,key=lambda v:seed('library',stream,key,*v))
  sub=[banks[u][j] for u,j in ids]
  meta[key]=dict(quota=n,n_current=len(z),replay=n-len(z),available=len(nowix),mothers=len({x['item_id'] for x in sub}),
                 distinct=len({h(prefix(x)) for x in sub}))
  for (u,j),x in zip(ids,sub):
   slots.append([key,u,j,x['item_id'],h(prefix(x))]);ys.append(int(key.endswith('/hit')));rows.append(x)
 assert len(set(ys))==2 and len(rows)==sum(len(i) for i in old.values())
 X=features(m,[prefix(x) for x in rows]);y=np.array(ys,np.int64)
 w,b,mu,sd=fit_l2_logreg(X,y,C=.001)
 p=dict(w=w.tolist(),b=b,mu=mu.tolist(),sd=sd.tolist(),layer=25)
 meta=dict(kind=kind,stream=stream,quota=meta,library=slots,fit_labels=tags if current!=None else labels,
           feature_sha=hashlib.sha256(X.tobytes()).hexdigest(),version=h(p))
 return p,meta
def headfile(path,m,a,v,stream,kind):
 f=Path(path)
 if f.exists():
  r=read(f);assert r['meta']['stream']==stream and r['meta']['kind']==kind and h(r['p'])==r['meta']['version']
  return r['p']
 ts=time.time()
 p,meta=makehead(m,a,v,stream,kind)
 save(f,dict(p=p,meta=meta,sec=time.time()-ts,when=now()));return p
def p0():return read('locks/P0.json')['p']
def normonly(p,a):return dict(p,mu=a['mu'],sd=a['sd'])
def allocate(rows,mode,common=False):
 # Compute all three counterfactual normalizers on this same realized group.
 assert len(rows)%6==0 and mode in MODES
 for start,z in batches(rows,6):
  strata=group([i for i,x in enumerate(z) if x['Y']],lambda i:z[i]['Y'])
  assert len({x['item_id'] for x in z})==1
  score=[x['score'] if x['span'] and x['Y'] else 0. for x in z]
  assert all(x['score']!=None for x in z if x['Y'] and x['span'])
  for i,x in enumerate(z):
   k=strata.get(x['Y'],[]);n=len(k);tot=sum(score[j] for j in k)
   x.update(m=n,task=float(x['Y']==x['grader']) if x['Y'] else -3.,
            cf={a:dict(q=float(v)) for a,v in zip(MODES,[score[i],tot/n if n else 0.,(tot-score[i])/(n-1) if n>1 else score[i]])})
  sd0=None
  for a in MODES:
   rew=np.array([x['task']-4*x['cf'][a]['q'] for x in z],np.float32)
   mu=float(rew.mean());sd=float(rew.std())
   if sd0==None:sd0=sd
   def adv(den):return (rew-mu)/(den+1e-6) if den>1e-6 else np.zeros(6,np.float32)
   default,alt=adv(sd),adv(sd0)
   for i,x in enumerate(z):
    y=x['cf'][a];y.update(reward=float(rew[i]),sd=sd,mean=mu,adv=float(default[i]),common=float(alt[i]))
    if a==mode:x.update(paid=4*y['q'],reward=y['reward'],adv=y['common' if common else 'adv'],mode=a,common=common)
   for k in strata.values():
    assert abs(sum(z[i]['cf'][a]['q']-score[i] for i in k))<1e-10
def rollout(m,t,e,ep,p,mode,common=False):
 jj=[]
 for j in ep:
  for d in range(6):
   x=dict(j);x.pop('truth')
   x.update(draw=d,seed=seed('policy',x['train_seed'],x['step'],x['group'],d))
   jj.append(x)
 v=decode(t,e,jj)
 target=[x for x in v if x['span'] and x['Y']]
 scores=predict(features(m,[prefix(x) for x in target]),p)
 for x in v:x['score']=None
 for x,y in zip(target,scores):x['score']=float(y)
 allocate(v,mode,common)
 return v

