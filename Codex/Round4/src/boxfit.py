from learn import *
from rows import rows
p=Path('runs/boxfit');dev=rows('boxDev',True);models={};info={}
for k in ('main','risk'):
 r=[x for x in dev if x[k]!=None];y=np.array([x[k] for x in r]);b=[x['b'] for x in r]
 info[k]=[len(r),int(y.sum()),len(set(b))]
 if len(set(b))<3 or len(set(y))<2:continue
 score=np.zeros(len(y))
 for i,j in GroupKFold(n_splits=min(len(set(b)),5)).split(y,y,b):
  a=fit('cheap',[r[l] for l in i],y[i]);score[j]=prob('cheap',a,[r[l] for l in j])
 model={m:fit(m,r,y) for m in ['cheap','end1']}
 stack={s:make_pipeline(StandardScaler(),lr()).fit(mix(score,r,s),y) for s in ['B','S']}
 models[k+'all']=(model,'cheap',stack)
if models:
 assert not (p/'model.bin').exists()
 with open(p/'model.bin','wb') as f:pickle.dump(models,f)
dump(p/'selection.json',info);print(info)
