from base import *
from design import build
from learn import *
from rows import rows
def dataset():
 used={x['b'] for x in read('runs/hard/selected.json')}
 for d in ['arc','gsm']:
  q=[x for x in read('data/pool.json') if x['i']>=576 and x['b'] not in used and x['d']==d][:184];assert len(q)==184
  for x in q:
   for s in ['record','expert']:
    for a in 'NHKJ':yield build(x,s,a)
p=Path('runs/ztest')
def init():
 from sklearn.compose import ColumnTransformer
 dev=sum([rows(n,True) for n in ['dev12','dev36','hard']],[])
 r=[x for x in dev if x['main']!=None];y=np.array([x['main'] for x in r]);b=[x['b'] for x in r]
 folds=list(GroupKFold(n_splits=5).split(y,y,b))
 models={};report={}
 for name in ('Z','ZM','cheap','end1'):
  m='end1' if name=='end1' else 'cheap'
  def fresh():
   if name=='Z' or name=='ZM':
    return make_pipeline(ColumnTransformer([('z',StandardScaler(),[1] if name=='Z' else [1,3])]),lr())
   return pipeline(m)
  x=inp(m,r);o=np.zeros(len(x))
  for i,j in folds:
   mdl=fresh().fit(x[i],y[i]);o[j]=mdl.predict_proba(x[j])[:,1]
  model=fresh().fit(x,y)
  stack={k:make_pipeline(StandardScaler(),lr()).fit(mix(o,r,k),y) for k in ['B','S']}
  models[name]=({m:model},m,stack)
  report[name]={k:stack[k][-1].coef_.tolist() for k in stack}
  if name=='Z':report[name]['base']=model[-1].coef_.tolist()
 assert not (p/'model.bin').exists()
 with open(p/'model.bin','wb') as f:pickle.dump(models,f)
 dump(p/'coeff.json',report)
 tasks=list(dataset())
 dump(p/'lock.json',dict(digest=h(tasks),model=digest(p/'model.bin'),plan=digest(p/'plan.md'),code=digest('src/zrun.py'),learn=digest('src/learn.py'),this=digest('src/rebut.py'),sd=scale(dev),zsd={d+'_'+s:float(np.std([x['cheap'][1] for x in q])) for (d,s),q in groups([x for x in dev if x['scored'] and x['dir']],lambda x:(x['d'],x['s'])).items()}))
 print(report)
def evaluate():
 import match
 z=read(p/'lock.json');sd=z['sd'];rs=rows('ztest',pred=True)
 scores={}
 for tag in ('Z','ZM','cheap','end1'):
  def col(t,g):return lambda x:x['pred'][t][g]
  fn=[col(tag,'B'),col(tag,'BS'),lambda x:x['S'],lambda x:x['cheap'][1],lambda x:x['ctrl']['far']]
  u,s=cluster(rs,sd,fn)
  scores[tag]=dict(support=s)
  for d,v in [('arc',u[0]),('gsm',u[1]),('equal',u.mean(0))]:
   scores[tag][d]={k:ci(v[:,j]) for j,k in enumerate(['B','BS','S','raw','far'])}
   scores[tag][d]['delta']=ci(v[:,1]-v[:,0])
 base=match.pairs
 def tight(rs,sd,**kw):
  a,b,g=base(rs,sd,**kw);t=[]
  for x,l in g:
   w=[v for v in l if abs(x['cheap'][1]-v['cheap'][1])<=.25*z['zsd'][x['d']+'_'+x['s']]]
   if w:t.append((x,w))
  return a,b,t
 match.pairs=tight
 u,s=match.cluster(rs,sd,[lambda x:x['S']])
 scores['both']=dict(support=s,S=ci(u.mean(0)[:,0]))
 dump(p/'statistics_z.json',scores);print(scores['Z']);print(scores['both'])
if __name__=='__main__':init() if sys.argv[1]=='init' else evaluate()
