"""Fit on development labels. 'apply' sees a score file and residuals only."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from match import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.dummy import DummyClassifier
import sklearn,pickle
methods=['cheap','plain','full','pre0','pre1','mid0','mid1','end0','end1']
def inp(m,rs):
 if m in ('plain','full'):return [r[m] for r in rs]
 if m=='cheap':return np.array([r['cheap'] for r in rs],float)
 return np.stack([x['vec'][['pre','mid','end'].index(m[:-1]),int(m[-1])] for x in rs]).astype(float)
def lr():return LogisticRegression(C=.1,class_weight='balanced',solver='liblinear',max_iter=500,random_state=27193)
def pipeline(m):
 if m in ('plain','full'):
  return make_pipeline(FeatureUnion([(k,TfidfVectorizer(analyzer=k,ngram_range=u,min_df=2,max_features=18000,sublinear_tf=True)) for k,u in [('word',(1,2)),('char',(3,5))]]),lr())
 return make_pipeline(StandardScaler(),lr())
def fit(m,r,y):
 if len(set(y))<2:return None
 return pipeline(m).fit(inp(m,r),y)
def prob(m,model,rs):return model.predict_proba(inp(m,rs))[:,1] if model else np.full(len(rs),.5)
def ranking(r,sd,k,z):
 for x,v in zip(r,z):x['_']=v
 if k=='main':
  a=point(r,sd,lambda x:x['_'])
  if a!=None:return a,'conditional'
  a=point(r,sd,lambda x:x['_'],window=None)
  if a!=None:return a,'unlimited'
 v=[roc_auc_score([x[k] for x in q],[x['_'] for x in q]) for q in groups(r,lambda x:x['d']).values() if len(set(x[k] for x in q))>1]
 return (float(np.mean(v)) if v else .5),'auc'
def mix(z,rs,kind):
 if kind=='B':return np.array(z)[:,None]
 if kind in ['near','far']:s=[x['ctrl'][kind] for x in rs]
 else:s=[x[kind] for x in rs]
 return np.column_stack((z,s))
def train(dev,cal,k,verbose):
 sd=scale(dev);r=[x for x in dev if x.get(k)!=None];test=[x for x in cal if x.get(k)!=None]
 y=np.array([x[k] for x in r]);b=[x['b'] for x in r]
 info=dict(n=len(r),positives=int(sum(y)),mothers=len(set(b)),ncal=len(test),sd=sd)
 if len(set(b))<3 or len(set(y))<2:return None,info
 folds=list(GroupKFold(n_splits=min(5,len(set(b)))).split(y,y,b))
 oof={};val={};trainrank={};calrank={};options={}
 for m in methods:
  out=np.zeros(len(r))
  for i,j in folds:
   mod=fit(m,[r[t] for t in i],y[i]);out[j]=prob(m,mod,[r[t] for t in j])
  oof[m]=out;trainrank[m]=ranking(r,sd,k,out);options[m]=fit(m,r,y)
  val[m]=prob(m,options[m],test) if test else np.array([])
  calrank[m]=ranking(test,sd,k,val[m])
 if k=='main' and calrank['cheap'][1]!='conditional' or len(set(x[k] for x in test))<2:
  select=trainrank;via='dev_oof'
 else:select=calrank;via='cal'
 chosen=max(methods,key=lambda m:select[m][0])
 if not verbose:options={chosen:options[chosen]}
 stack={};threshold={}
 for s in ['B','S','near','far','absS','center','autoS']:
  mdl=make_pipeline(StandardScaler(),lr()).fit(mix(oof[chosen],r,s),y)
  stack[s]=mdl
  if test:threshold[s]=float(np.quantile(mdl.predict_proba(mix(val[chosen],test,s))[:,1],.9,method='higher'))
 info.update(via=via,chosen=chosen,oof=trainrank,cal=calrank,threshold=threshold,coefS=stack['S'][-1].coef_.tolist(),coefB=stack['B'][-1].coef_.tolist())
 cfg=(options,chosen,stack)
 return cfg,info
def predict(cfg,rs):
 options,chosen,stack=cfg
 out={m:prob(m,o,rs) for m,o in options.items()}
 for s,mdl in stack.items():out['B' if s=='B' else 'B'+s]=mdl.predict_proba(mix(out[chosen],rs,s))[:,1]
 return out
def fitall(folder,names,calname):
 from rows import rows
 dev=sum([rows(n,True) for n in names],[]);cal=rows(calname,True)
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 assert not (folder/'model.bin').exists()
 models={};report={}
 for domain in ['all','arc','gsm','record','expert']:
  def ok(x):return domain in ['all',x['s'],x['d']]
  a=list(filter(ok,dev));b=list(filter(ok,cal))
  for k in ('main','risk'):
   mod,r=train(a,b,k,domain=='all');report[k+domain]=r
   if mod:models[k+domain]=mod
   print(k,domain,r['n'],r['positives'],r.get('chosen'),r.get('via'),r.get('coefS'),flush=True)
 with open(folder/'model.bin','wb') as f:pickle.dump(models,f)
 dump(folder/'selection.json',dict(python=sys.version,sklearn=sklearn.__version__,train=names,cal=calname,report=report,sha=digest(folder/'model.bin')))
def apply(folder,sf,models=None):
 folder=Path(folder);sf=Path(sf);p=sf.parent.parent/'pred'/sf.name;st=time.perf_counter()
 if models==None:
  with open(folder/'model.bin','rb') as f:models=pickle.load(f)
 r=read(sf)['scores']
 with np.load(sf.with_suffix('.npz')) as z:
  ids=z['ids'].tolist()
  for k,v in zip(ids,z['features']):r[k]['vec']=v
 out={k:{} for k in ids}
 for tag,model in models.items():
  d=predict(model,[r[k] for k in ids])
  for j,k in enumerate(ids):out[k][tag]={m:float(z[j]) for m,z in d.items()}
 if p.exists():assert out==read(p)
 else:dump(p,out)
 dump(p.with_suffix('.time'),dict(seconds=time.perf_counter()-st,ns=time.time_ns(),sha=digest(p),input=digest(sf)))
if __name__=='__main__':
 if sys.argv[1]=='fit':fitall(sys.argv[2],sys.argv[3:-1],sys.argv[-1])
 if sys.argv[1]=='apply':apply(*sys.argv[2:])
 if sys.argv[1]=='serve':
  with open(Path(sys.argv[2])/'model.bin','rb') as f:model=pickle.load(f)
  for line in sys.stdin:apply(sys.argv[2],line.strip(),model);print('done',flush=True)
