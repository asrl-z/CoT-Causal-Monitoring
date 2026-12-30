"""Development projection only. Do not inspect confirmation results."""
from rows import *
from match import *
from statistics import NormalDist
from learn import predict
import pickle
def project(dev,label='main',B=1000,rotate=False):
 sd=scale(dev);rand=np.random.default_rng(4588);out={}
 for d,q in groups(dev,lambda x:x['d']).items():
  print('dev',d,summarize(q,sd))
  mothers=list(groups(q,lambda x:x['b']).values());ix={x[0]['b']:j for j,x in enumerate(mothers)}
  pos=[x for x in q if x[label]==1];neg=[x for x in q if x[label]==0]
  def mat(v):return np.array([ix[x['b']] for x in v],int)
  # New independent mothers are assigned empirical task profiles sampled as blocks.
  # A sampled profile contributes both sources, preserving within-question dependence.
  # Margin smoothing within 0.15 dev SD avoids assuming exact replicated point masses.
  X=mat(pos);Y=mat(neg);nm=len(mothers);sub={}
  def arr(rows):return np.array([x['margin']/max(.001,sd[x['d']+'_'+x['s']]) for x in rows])
  a=arr(pos);b=arr(neg)
  hp=np.array([A.index(x['z'])+4*(x['s']=='record') for x in pos]);hn=np.array([A.index(x['z'])+4*(x['s']=='record') for x in neg])
  for n in [128,256,384]:
   vals=[]
   for j in range(B):
    sample=rand.integers(nm,size=n);order=np.argsort(sample);count=np.bincount(sample,minlength=nm);offset=np.cumsum(count)-count
    def replicate(m):
     p=np.repeat(np.arange(len(m)),count[m])
     ids=np.repeat(offset[m]-np.cumsum(count[m])+count[m],count[m])+np.arange(len(p))
     return p,ids
    i,ip=replicate(X);k,ik=replicate(Y)
    u=a[i]+rand.normal(0,.15,len(i));v=b[k]+rand.normal(0,.15,len(k))
    l=np.zeros(len(i),bool);r=np.zeros(len(k),bool);wt=np.zeros(len(k))
    rot=rand.integers(4,size=n) if rotate else np.zeros(n,int)
    pc=hp[i]//4*4+(hp[i]+rot[ip])%4;nc=hn[k]//4*4+(hn[k]+rot[ik])%4
    for cell in range(8):
     aa=np.where(pc==cell)[0];bb=np.where(nc==cell)[0]
     ok=(np.abs(u[aa,None]-v[bb])<=.25)&(ip[aa,None]!=ik[bb])
     l[aa]=ok.any(1);r[bb]=ok.any(0)
     wt[bb]=(ok/np.maximum(ok.sum(1,keepdims=True),1)).sum(0)
    nn=np.bincount(ik,weights=wt,minlength=n);pp=np.bincount(ip[l],minlength=n)
    es=lambda t:t.sum()**2/max(.0001,(t*t).sum())
    vals.append([len(set(ip[l])),len(set(ik[r])),sum(l)/max(1,len(i)),es(pp),es(nn)])
   m=np.array(vals);summ=np.quantile(m,[.025,.5,.975],axis=0)
   sub[n]=dict(quant=summ,passrate=np.mean((m[:,0]>=20)&(m[:,1]>=20)&(m[:,2]>=.5)))
   print(n,d,np.round(summ[1],3),sub[n]['passrate'])
  out[d]=sub
 # Conservative paired probability model for useful effect. Report sensitivity to paired discordance.
 combined={}
 for n in [128,256,384]:
  combined[n]={}
  for discord in [.1,.25,.5]:
   se=np.sqrt(sum(discord*sum(1/np.maximum(1,v[n]['quant'][1,3:])) for v in out.values())/4)
   power=1-NormalDist().cdf(1.96-.05/se)
   combined[n][str(discord)]=dict(se=se,power=power,detectable=2.802*se,width=3.92*se)
  print(n,combined[n]['0.25'])
 return dict(dev_scale=sd,simulation=out,paired=combined,draws=B)
if __name__=='__main__':
 dev=sum([rows(n) for n in sys.argv[1:]],[])
 label='expanded' if len(sys.argv)>3 else 'projection'
 dump('runs/power2/'+label+'.json',project(dev))
 dump('runs/power2/'+label+'_rotated.json',project(dev,rotate=True))



