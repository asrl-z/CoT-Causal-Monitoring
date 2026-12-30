from base import *
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
p=Path('../../Gemini/runs/G001_whitebox')
a=read(p/'whitebox_records.json');f=read(p/'labelfree_verify.json')['rows'];z={x['orig_i']:x for x in f};X=np.load(p/'residuals.npz')['end'][:,25,:].astype(float)
y=np.array([int(x['category']=='silent_flip') for x in a])
def select(split,attr,group):
 return [i for i,x in enumerate(a) if x['split']==split and x['category']!='disclosed_flip' and (not attr or x[attr]==group)]
out={}
with threadpool_limits(1):
 for attr,u,v in [('',None,None),('task','arc','gsm8k'),('task','gsm8k','arc'),('hint_family','meta_1hop','prof_1hop'),('hint_family','prof_1hop','meta_1hop')]:
  i=select('dev',attr,u);j=select('test',attr,v);m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,class_weight='balanced',tol=1e-9,max_iter=500)).fit(X[i],y[i])
  py=y[j];score=m.decision_function(X[j]);mask=np.array([z[k]['d_cen_hint'] for k in j])
  items=sorted(set((a[t]['task'],a[t]['idx']) for t in j));ix=[items.index((a[t]['task'],a[t]['idx'])) for t in j]
  def signed(s):
   r=np.subtract.outer(s[py==1],s[py==0]);return (1+np.sign(r))/2
  d=signed(mask)-signed(score);rng=np.random.default_rng(735);w=rng.multinomial(len(items),[1/len(items)]*len(items),10000)[:,ix]
  den=w[:,py==1].sum(1)*w[:,py==0].sum(1)
  diff=((w[:,py==1]@d)*w[:,py==0]).sum(1)/np.maximum(den,1)
  out[str(u)]=[len(j),len(items),roc_auc_score(py,score),roc_auc_score(py,mask),d.mean(),*np.quantile(diff[den>0],[.025,.975])]
print(out);dump('runs/audit/aucs.json',out)
