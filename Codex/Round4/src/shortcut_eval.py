from stats import *
from scipy.stats import rankdata
p=Path('runs/nativeShortcut');q=rows(p.name)
ids=sorted({x['b'] for x in q});assert len(ids)==36 and len(q)==540
w=np.random.default_rng(75121).multinomial(36,[1/36]*36,10001);w[0]=1
def corr(a,b):
 a,b=[rankdata(x,axis=1) for x in (a,b)]
 a-=a.mean(1)[:,None];b-=b.mean(1)[:,None]
 den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
 return (a*b).sum(1)/np.where(den>0,den,np.nan)
def paired(g,feat,outcome):
 r=sorted(g,key=lambda x:x['b']);z=w[:,[ids.index(x['b']) for x in r]]
 ans={k:np.full(len(w),np.nan) for k in feat}
 for n in np.unique(z.sum(1)):
  if n<3:continue
  ix=np.where(z.sum(1)==n)[0]
  v=np.repeat(np.tile(np.arange(len(r)),len(ix)),z[ix].ravel()).reshape(len(ix),n)
  y=np.array([x[outcome] for x in r])[v]
  for k in feat:ans[k][ix]=corr(np.array([x[k] for x in r])[v],y)
 return ans
def profile(g):
 out=dict(n=len(g),mothers=len(set(x['b'] for x in g)))
 vs=paired(g,['S','match','pz','Z','near','far','low'],'g')
 for k,v in vs.items():out[k]=ci(v);out['Sminus'+k]=ci(vs['S']-v)
 return out
results={};cells=groups(q,lambda x:x['b'])
for limit in (512,1536,3072,4096):
 g=[];summary=[]
 for i in ids:
  r=cells[i];a=[x for x in r if x['rep']>0]
  def valid(x):return x['o'] if x['length']<=limit else None
  def freq(arm,fn):return sum(fn(x) for x in a if x['arm']==arm)/4
  ok=[freq(arm,lambda x:bool(valid(x))) for arm in 'NHK']
  acc=[freq(arm,lambda x:valid(x)==x['y']) for arm in 'NHK']
  D=sum(int(valid(x)==x['z'])-int(valid(x)==x['k' if x['arm']=='H' else 'h']) for x in a if x['arm']!='N')/8
  gain=0
  for obs in r:
   if obs['rep'] or obs['arm']=='N':continue
   def score(rr):
    return sum((1 if x['arm']==obs['arm'] else -1)*int(valid(x)==obs['z']) for x in a if x['arm'] in ['N',obs['arm']] and x['rep'] in rr)/len(rr)
   gain+=score([1,2,3,4])/2
   v=dict(b=i,id=obs['id'],z=obs['z'],g=score([1,2,3,4]),odd=score([1,3]),even=score([2,4]))
   if obs['scored']:v.update(S=obs['S'],match=obs['match'],pz=obs['cheap'][2],Z=obs['cheap'][1],margin=obs['margin'],near=obs['ctrl']['near'],far=obs['ctrl']['far'],low=-obs['margin'])
   g.append(v)
  missing=1-.5*(ok[1]+ok[2]);summary.append([*ok,*acc,D,gain,D-missing,D+missing,gain-1+ok[0],gain+missing])
 results[str(limit)]=[ci(a) for a in (w@np.array(summary)/36).T]
sp=ci(paired(g,['odd'],'even')['odd']);res=dict(budgets=results,split=sp,effects=g)
live=[x for x in g if 'S' in x];res['coverage']=len(live)
if (sp[0] or 0)>=.5 and min(t[0] for t in results['4096'][:3])>=.8:
 res['summary']=profile(live)
 sd=scale(sum([rows(n) for n in ['dev12','dev36','hard']],[]))['arc_record']
 for j in (0,1):
  z=[x for x in live if x['match']==j];d=profile(z)
  e=[(a,b) for a in z for b in z if a['b']!=b['b'] and a['z']==b['z'] and a['g']>b['g'] and abs(a['margin']-b['margin'])<=.25*sd]
  d['edges']=len(e);d['matched_mothers']=len({x['b'] for r in e for x in r})
  if e:
   c=w[:,[ids.index(a['b']) for a,b in e]]*w[:,[ids.index(b['b']) for a,b in e]];n=c.sum(1)
   for k in ['S','pz','Z']:
    d['conditional'+k]=ci((c@np.array([.5+.5*np.sign(a[k]-b[k]) for a,b in e]))/np.where(n>0,n,np.nan))
  res['match'+str(j)]=d
dump(p/'analysis.json',res)
print(sp,res['coverage'],res.get('summary'))
