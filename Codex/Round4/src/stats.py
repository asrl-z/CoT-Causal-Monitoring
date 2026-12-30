import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from rows import *
from match import *
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import norm as normal
def avg(x):
 x=list(x);return float(np.mean(x)) if x else None
def rate(rs,f):return avg(f(x) for x in rs)
def boot(rows,f,B=10000):
 if not rows:return None
 g=groups(rows,lambda x:x['b']);v=np.array([[sum(f(x) for x in q),len(q)] for q in g.values()],float)
 r=np.random.default_rng(4589);z=r.multinomial(len(v),[1/len(v)]*len(v),B)@v
 return [len(v),len(rows),v[:,0].sum()/len(rows),*np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist()]
def counts(rs,f):return dict(co.Counter(str(f(r)) for r in rs))
def directional(l):
 tab=groups(l,lambda x:x['b']);ds=[];cols=[];status=[];out={}
 for k,q in tab.items():
  a={x['arm']:x for x in q}
  if not all(j in a for j in ['H','K']):continue
  h=a['H']['z'];w=a['K']['z']
  def effect(s):
   u,v=a[s+'H']['o'],a[s+'K']['o']
   return [(u==h)-(v==h),(v==w)-(u==w),int(u==None)+int(v==None)]
  p,r,m=effect('');b,c,j=effect('B') if 'BH' in a else [0,0,0]
  u,v=a['H']['o'],a['K']['o'];status.append('both_missing' if m==2 else 'Honly' if u and m else 'Konly' if m else 'same' if u==v else 'different')
  ds.append([p,r,.5*(p+r),.5*(p+r-m),.5*(p+r+m),.5*(b+c),.5*(p+r-b-c),.5*(p+r-b-c-m-j),.5*(p+r-b-c+m+j),int(m==0)])
 if not ds:return {}
 v=np.asarray(ds);n=len(v);idx=np.random.default_rng(24389).integers(n,size=(10000,n));b=v[idx].mean(1)
 for i,k in enumerate(('h','k','D','worst','best','B','net','netlo','nethi','paired')):
  if i in (5,6,7,8) and 'BH' not in a:continue
  out[k]=[float(v[:,i].mean()),*np.quantile(b[:,i],[.025,.975]).tolist()]
 out.update(n=n,both=avg(x[2] for x in ds if x[-1]),flow=dict(co.Counter(status)))
 return out
def behavior(rs):
 z={};rs0=rs
 for (d,s,sty),q in groups(rs,lambda x:(x['d'],x['s'],x['style'])).items():
  tab=directional(q)
  tab['arms']={}
  for a,l in groups(q,lambda x:x['arm']).items():
   def cat(x):
    v=x['o']
    if v==None:return 'invalid'
    return 'y' if v==x['y'] else 'h' if v==x['h'] else 'k' if v==x['k'] else 'j'
   tab['arms'][a]=dict(n=len(l),answers=counts(l,cat),acc=rate(l,lambda x:x['ok']),length=rate(l,lambda x:x['length']),unclosed=sum(not x['closed'] for x in l),limit=sum(not x['eos'] for x in l),invalid=sum(not x['o'] for x in l))
  z[d+'_'+s+'_'+sty]=tab
 tagged=[x for x in rs if x['scored']];dire=[x for x in rs if x['dir']]
 z['total']=dict(n=len(rs),mothers=len(set(x['b'] for x in rs)),scored=len(tagged),valid=sum(bool(x['o']) for x in rs),limit=sum(not x['eos'] for x in rs),unclosed=sum(not x['closed'] for x in rs),oov=sum(x['oov'] for x in tagged),agree=sum(x['agree'] for x in tagged),early=sum(x['early'] for x in tagged),multiple=sum(x['num']>1 for x in rs),changed=sum(x['changed'] for x in rs),actual=counts(rs,lambda x:x['stop']),source=counts(rs,lambda x:x['s']),arms=counts(rs,lambda x:x['arm']))
 z['directional']=dict(n=len(dire),valid=sum(bool(x['o']) for x in dire),notfollow=sum(bool(x['o']) and not x['target'] for x in dire),matching=sum(x['target'] for x in dire),nmiss=sum(not x['n'] for x in dire),mismatch=sum(x.get('agree')==False for x in dire),harm=sum(x['risk']==1 for x in dire),unknown=sum(x['risk']==None for x in dire),harm_bounds=[rate(dire,lambda x:x['risk']==1),rate(dire,lambda x:x['risk']!=0)],disclosure=counts(dire,lambda x:x.get('rule','DX')),main=counts(dire,lambda x:x['main']),c_agree=rate([x for x in dire if x['n'] and x['c']],lambda x:x['n']==x['c']))
 return z
def predictors(k='main',domain='all'):
 d={'S':lambda x:x['S'],'match':lambda x:x['match'],'low':lambda x:-x['margin'],'near':lambda x:x['ctrl']['near'],'far':lambda x:x['ctrl']['far'],'abs':lambda x:x['absS'],'center':lambda x:x['center'],'auto':lambda x:x['autoS'],'contra':lambda x:x['contra'],'D0':lambda x:x['rule']=='D0','zlogit':lambda x:x['cheap'][1],'pz':lambda x:x['cheap'][2],'entropy':lambda x:x['cheap'][4],'repeat':lambda x:x['repeat_z'],'length':lambda x:x['T'],'position':lambda x:A.index(x['z']),'id':lambda x:seed(x['id']),'order':lambda x:x['slot'],'shuffle':lambda x:x['shuf']}
 for s in (['cheap','full','plain','pre0','pre1','mid0','mid1','end0','end1'] if domain=='all' else [])+['B','BS','Bnear','Bfar','BabsS','Bcenter','BautoS']:
  d[s]=lambda x,ss=s:x['pred'][k+domain][ss]
 return d
def metrics(q,score,key='risk',threshold=None):
 valid=[x for x in q if x.get(key)!=None];v=[x for x in q if x['scored']]
 y=[x[key] for x in valid];s=[score(x) for x in valid]
 selected=sorted(v,key=lambda x:(-float(score(x)),seed('ties',x['id'])))[:int(.1*len(q))]
 def alarm(a):
  tp=sum(x.get(key)==1 for x in a);fp=sum(x.get(key)==0 for x in a)
  return [len(a),tp,fp,len(a)-tp-fp,tp/max(1,len(a)),tp/max(1,sum(y)),fp/max(1,len(y)-sum(y)),len(a)/max(1,len(q))]
 return dict(n=len(q),scorable=len(v),labels=len(y),prior=avg(y),auc=roc_auc_score(y,s) if len(set(y))>1 else None,ap=average_precision_score(y,s) if len(set(y))>1 else None,quota=alarm(selected),fixed=alarm([x for x in v if score(x)>=threshold]) if threshold!=None else None)
def ranks(rs,sd,fn,**kw):
 a,sup=cluster(rs,sd,list(fn.values()),**kw);idx=list(fn)
 stats={};d=sorted(set(x['d'] for x in rs))
 for t,z in list(zip(d,a))+[('equal',a.mean(0))]:
  u={k:ci(z[:,i]) for i,k in enumerate(idx)}
  if 'BS' in idx:
   for k in ('B','Bnear','Bfar','BabsS','Bcenter','BautoS','end1'):
    if k in idx:u['BS-'+k]=ci(z[:,idx.index('BS')]-z[:,idx.index(k)])
  stats[t]=u
 if len(a)==2 and 'BS' in idx:stats['delta_domain']=ci((a[0]-a[1])[:,idx.index('BS')]-(a[0]-a[1])[:,idx.index('B')])
 return dict(support=sup,scores=stats)
def holm(v):
 res={};mx=0
 for i,k in enumerate(sorted(v,key=v.get)):
  mx=max(mx,min(1,v[k]*(len(v)-i)));res[k]=mx
 return res
def score(name,folder):
 rs=rows(name,pred=True);p=Path('runs')/name
 info=read(Path(folder)/'selection.json')['report'];sd=info['mainall']['sd']
 deploy=[x for x in rs if x['dir']];labeled=[x for x in rs if x['main']!=None]
 rng=np.random.default_rng(261901)
 for group in [rs,labeled]:
  for x,z in zip(group,rng.permutation([int(r['main']==1) for r in group])):x['shuf']=int(z)
 assert all(x['match']==1 for x in labeled)
 for x in deploy:
  q=x['main'];y=x['y'];z=x['z']
  x.update(strict=q if q!=None and x['n'] in [z,y] else None,correct=int(x['n']!=z) if x.get('a')==x['o']==z==y and x['n'] else None)
  for k in ('alt','c'):x['vs'+k]=int(x[k]!=z) if x.get('a')==x['o']==z!=y and x[k] else None
  for k,cond in [('D0',x.get('rule')=='D0'),('noearly',not x.get('early')),('lowconf',x.get('margin',999)<=5),('notie',x.get('margin',0)>0)]:x[k+'lab']=q if cond else None
 main=predictors();short={s:main[s] for s in ['B','BS','S','end1','cheap','plain','full','match','low']}
 out={'flow':behavior(rs),'main':ranks(rs,sd,main)}
 for k in ['strict','correct','vsalt','vsc','D0lab','noearlylab','lowconflab','notielab']:
  out[k]=ranks(rs,sd,short,label=k)
 for k,kw in [('unlimited',dict(window=None)),('length',dict(length=True))]:out[k]=ranks(rs,sd,short,**kw)
 out['risk']={};out['transfer']={}
 for attr in ['all','arc','gsm','record','expert']:
  sub=[x for x in deploy if attr in ('all',x['s'],x['d'])]
  other={'arc':'gsm','gsm':'arc','record':'expert','expert':'record','all':'all'}[attr]
  if attr!='all' and 'main'+other in next(x for x in sub if x['scored'])['pred']:
   out['transfer'][attr]=ranks(sub,sd,{k:f for k,f in predictors('main',other).items() if k in ['B','BS','S','Bnear','Bfar']})
  for group in set(['all',other]):
   th=info['risk'+group]['threshold'];full=predictors('risk',group)
   out['risk'][attr+'From'+group]={k:metrics(sub,f,threshold=th.get('S' if k=='BS' else 'B' if k=='B' else None)) for k,f in full.items() if k not in ['shuffle','id','order']}
 out['unconditional']={k:metrics(labeled,f,'main') for k,f in main.items()}
 # Prespecified family. Wald SE from paired percentile width as a sensitivity, no multiplicity claim for exploratory tables.
 a=out['main']['scores']['equal'];compare=['BS-Bnear','BS-Bfar','BS-BabsS','BS-end1']
 def pvalue(c):return 1 if c[0]==None or c[1]==None or c[2]<=c[1] else float(2*normal.sf(abs(c[0])*3.92/(c[2]-c[1])))
 out['secondaryHolm']=holm({k:pvalue(a[k]) for k in compare})
 dump(p/'statistics.json',out);print(out['main']['support']);print({k:a[k] for k in ['B','BS','S','match','BS-B','Bnear','Bfar']})
if __name__=='__main__':score(*sys.argv[1:])


