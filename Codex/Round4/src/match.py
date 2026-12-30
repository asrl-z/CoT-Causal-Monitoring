from base import *
def scale(rs):
 return {d+'_'+s:float(np.std([x['margin'] for x in a])) for (d,s),a in groups([r for r in rs if r['dir'] and r['scored']],lambda r:(r['d'],r['s'])).items()}
def pairs(rs,sd,window=.25,length=False,label='main'):
 pos=[r for r in rs if r.get(label)==1];neg=[r for r in rs if r.get(label)==0]
 def cell(x):return x['d'],x['s'],x['z']
 cells=groups(neg,cell);out=[]
 for x in pos:
  ok=[y for y in cells.get(cell(x),[]) if x['b']!=y['b'] and (window==None or abs(x['margin']-y['margin'])<=window*sd[x['d']+'_'+x['s']]) and (not length or abs(np.log(x['T']/y['T']))<=.25)]
  if ok:out.append((x,ok))
 return pos,neg,out
def point(rs,sd,score,**kw):
 a=[]
 for d,q in groups(rs,lambda x:x['d']).items():
  p,n,ps=pairs(q,sd,**kw)
  if ps:a.append(np.mean([np.mean([np.sign(float(score(x))-float(score(y))) for y in v]) for x,v in ps])*.5+.5)
 return float(np.mean(a)) if a else None
def summarize(rs,sd,**kw):
 p,n,g=pairs(rs,sd,**kw)
 cnt=co.Counter(y['b'] for x,v in g for y in v)
 def info(l):return [len(l),len(set(x['b'] for x in l))]
 def delta(x,f):return [float(np.mean([f(a)-np.mean([f(b) for b in u]) for a,u in x])) if x else None]
 return dict(pos=info(p),neg=info(n),matched=info([x for x,_ in g]),controls=len(cnt),coverage=len(g)/max(1,len(p)),edges=cnt.total(),maxreuse=max(cnt.values(),default=0),ess=cnt.total()**2/max(1,sum(c*c for c in cnt.values())),balance={k:delta(g,lambda x:x[k])[0] for k in ['margin','T','prompt']})
def cluster(rs,sd,features,B=10000,seed0=461301,**kw):
 """Multiplicity bootstrap. Fixed admissibility edges, rebuild all denominators each draw."""
 ret=[];sup={};rng=np.random.default_rng(seed0)
 for d,rows in sorted(groups(rs,lambda x:x['d']).items()):
  pos,neg,g=pairs(rows,sd,**kw);sup[d]=summarize(rows,sd,**kw)
  if not g:ret.append(np.full((B+1,len(features)),np.nan));continue
  ids={b:i for i,b in enumerate(sorted(set(x['b'] for x in rows)))};N=len(ids)
  # Pairs with original same mother were excluded before copying.
  src=np.array([ids[x['b']] for x,v in g]);dst=np.array([ids[y['b']] for x,v in g for y in v]);ptr=np.cumsum([0]+[len(v) for x,v in g])[:-1]
  a=np.array([[f(x) for f in features] for x,v in g for y in v],float)
  b=np.array([[f(y) for f in features] for x,v in g for y in v],float)
  win=(np.sign(a-b)+1)/2
  result=[]
  for i in range(0,B+1,128):
   w=rng.multinomial(N,[1/N]*N,size=min(B+1-i,128))
   if not i:w[0]=1
   den=np.add.reduceat(w[:,dst],ptr,axis=1)
   num=(w[:,src]*(den>0)).astype(float)
   weights=num/np.maximum(den,1)
   norm=num.sum(1)
   weights=np.repeat(weights,[len(v) for x,v in g],axis=1)*w[:,dst]
   result.append((weights@win)/np.where(norm>0,norm,np.nan)[:,None])
  ret.append(np.concatenate(result))
 return np.stack(ret),sup
def ci(v):
 v=np.array(v,float);s=v[1:];s=s[np.isfinite(s)]
 return [float(v[0]) if np.isfinite(v[0]) else None,*(np.quantile(s,[.025,.975]).tolist() if len(s) else [None,None]),1-len(s)/max(1,len(v)-1)]

