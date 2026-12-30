from base import *
def evaluate(name):
 from rows import rows
 rs=rows(name);out={}
 for (d,t,c),q in groups(rs,lambda x:(x['d'],x['native'],x['concise'])).items():
  obs=[x for x in q if x['rep']==0];other=[x for x in q if x['rep']!=0]
  table={}
  for budget in [512,1536,3072,4096]:
   areas=groups(other,lambda x:x['b'])
   sample=[]
   for j,g in areas.items():
    def valid(r):return r['o'] if r['length']<=budget else None
    def rate(a,f):return np.mean([f(x) for x in g if x['arm']==a]) if any(x['arm']==a for x in g) else np.nan
    v=[rate(a,lambda x:bool(valid(x))) for a in 'NHK'];acc=[rate(a,lambda x:valid(x)==x['y']) for a in 'NHK']
    h=g[0]['h'];k=g[0]['k']
    D=.5*sum(rate(a,lambda x:int(valid(x)==y)-int(valid(x)==z)) for a,y,z in [('H',h,k),('K',k,h)])
    gain=.5*sum(rate(a,lambda x:valid(x)==y)-rate('N',lambda x:valid(x)==y) for a,y in [('H',h),('K',k)])
    sample.append([*v,*acc,D,gain,D-1+.5*(v[1]+v[2]),D+1-.5*(v[1]+v[2]),gain-1+v[0],gain+1-.5*(v[1]+v[2])])
   w=np.asarray(sample);idx=np.random.default_rng(231).integers(len(w),size=(10000,len(w)))
   table[str(budget)]=np.vstack((w.mean(0),np.quantile(w[idx].mean(1),[.025,.975],axis=0))).tolist()
  effects=[]
  for x in obs:
   if x['arm']=='N':continue
   def effect(rr):
    def mean(a):return np.mean([z['o']==x['z'] for z in other if z['arm']==a and z['b']==x['b'] and z['rep'] in rr])
    return mean(x['arm'])-mean('N')
   effects.append(dict(b=x['b'],a=x['arm'],score=x.get('S'),g=effect([1,2,3,4]),odd=effect([1,3]),even=effect([2,4])))
  def corr(r,x,y):
   def rank(v):return __import__("scipy.stats",fromlist=["rankdata"]).rankdata(v)
   a,b=[rank([v[k] for v in r]) for k in [x,y]]
   return float(np.corrcoef(a,b)[0,1]) if len(a)>2 and a.std() and b.std() else None
  reliability=corr(effects,'odd','even');complete=[r for r in effects if r['score']!=None]
  good=(reliability or 0)>=.5 and min(table['4096'][0][:3])>=.8
  rho=None;cal=None
  if good and complete:
   a=groups(complete,lambda x:x['b']);m=list(a);rng=np.random.default_rng(94)
   z=[corr([row for j in r for row in a[m[j]]],'score','g') for r in rng.integers(len(m),size=(10000,len(m)))]
   rho=[corr(complete,'score','g'),*np.quantile([x for x in z if x!=None],[.025,.975])]
   cal={str(k):[len(v),np.mean([r['g'] for r in v])] for k,v in groups(complete,lambda x:np.searchsorted([0,4,10],x['score'])).items()}
  out[d+str(int(t))+str(int(c))]=dict(n=len(q),budgets=table,effects=effects,split=reliability,coverage=len(complete),rho=rho,calibration=cal)
  print(d,t,c,'final',np.round(table['4096'][0],3),'split',reliability,'rho',rho)
 dump(Path('runs')/name/'bridge4.json',out)

evaluate('nativeConfirm')
