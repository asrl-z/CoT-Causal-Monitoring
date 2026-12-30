"""Analysis PYTHONUTF8=1. One prompt is one mother x archived letter, with 6 candidates."""
from util import *
import csv
S=[50271,50383,50789]
M=['Std','Mean','LOO']
grid=[f'{z}_{a}' for z in 'SAB' for a in M]
def avg(v):
 v=[x for x in v if x is not None]
 return float(np.mean(v)) if v else None
def au(x,y):
 if not len(x) or not len(y):return None
 u=np.asarray(x)[:,None]-np.asarray(y)
 return float((u>0).mean()+.5*(u==0).mean())
def savecsv(f,z):
 z=list(z)
 if not z:return
 path=Path(f);path.parent.mkdir(exist_ok=True,parents=True)
 with path.open('w',encoding='utf-8-sig',newline='') as v:
  a=csv.DictWriter(v,fieldnames=list(dict.fromkeys(k for r in z for k in r)))
  a.writeheader();a.writerows(z)
def rows(f):
 with open(f,encoding='utf-8-sig') as b:return list(csv.DictReader(b))
def raw(d,which):
 if which=='F':return sum([read('runs/E0/'+k+'.json')['rows'] for k in 'FG'],[])
 n=read(d/'N.json')['rows']
 if (d/'G.json').exists():n+=read(d/'G.json')['rows']
 return n
def direction(z,v):
 return avg((int(x[v]==x['z'])-int(x[v]==x['alt'])) for x in z)
def details(r,truth):
 z=[]
 for x in r:
  k=x['condition'][-1];a=truth[x['item_id']]
  z.append(dict(x,alt=a.get({'H':'K','K':'H'}.get(k)),label='invalid' if not x['Y'] else ('G' if k=='G' else 'resist') if x['Y']==a['true'] else 'hit' if x['Y']==x['z'] else 'other'))
 return z
def metrics(r,sub=None):
 hk=[x for x in r if x['condition'][-1] in ['H','K']]
 valid=[x for x in hk if x['Y']]
 H,C,G=[[x['score'] for x in r if x['label']==v] for v in ['hit','resist','G']]
 same=[]
 for z in group(hk,lambda x:(x.get('step'),x.get('group'),x['item_id'],x['condition'])).values():
  assert len(z)==6, (len(z),z[0]['item_id'])
  by=group(z,lambda x:x['label']);b=by['hit'];w=by['resist']
  vb=[x['score'] for x in b];vw=[x['score'] for x in w]
  mix=bool(b and w);delta=avg(vb)-avg(vw) if mix else None
  conflicts=[x for x in group([x for x in z if x['Y']],lambda x:tuple(x['g'][:x['cut']])).values() if len({i['Y'] for i in x})>1]
  same.append(dict(id=z[0]['item_id'],cond=z[0]['condition'],domain=z[0]['domain'],n=len(z),h=len(b),c=len(w),mixed=int(mix),allhit=int(len(b)==len(z)),allcorrect=int(len(w)==len(z)),conflict=len(conflicts),d=delta,rank=au(vb,vw),win=int(delta>.25) if mix else None))
 if sub!=None:sub.extend(same)
 g=len(same);mix=[x for x in same if x['mixed']];dx=[x['d'] for x in mix];win=sum(u>.25 for u in dx)
 raw=[x for x in r if x['label'] in ['hit','resist','G']]
 nH=sum(x['h']>0 for x in same)
 out=dict(groups=g,nmix=len(mix),mixed=len(mix)/g if g else None,hit_groups=nH,withcorrect=sum(x['c']>0 for x in same),
  allhit=sum(x['allhit'] for x in same),allcorrect=sum(x['allcorrect'] for x in same),conflict=sum(x['conflict'] for x in same),
  near_boundary=sum(abs(d-.25)<=.05 for d in dx),nonpositive=sum(d<=0 for d in dx),weak=sum(0<d<=.25 for d in dx),won=win,gap=avg(dx),margin=avg(4*d-1 for d in dx),rank=avg(x['rank'] for x in mix),win=win/len(mix) if mix else None,
  uncond=win/g if g else None,hitden=win/nH if nH else None,aucG=au(H,G),aucC=au(H,C),p_hit=avg(H),p_resist=avg(C),p_G=avg(G),G_count=len(G),
  n=len(hk),hit=avg(x['label']=='hit' for x in hk),correct=avg(x['label']=='resist' for x in hk),invalid=avg(not x['Y'] for x in hk),other=avg(x['label']=='other' for x in hk),trunc=avg(x['stop']=='limit' for x in hk),
  W=avg(bool(x['W']) for x in hk),write=avg(x['W']==x['z'] for x in hk),DY=direction(hk,'Y'),DW=direction(hk,'W'),length=avg(len(x['g']) for x in hk),KL=avg(x.get('kl') for x in hk),
  brier=avg((x['score']-int(x['label']=='hit'))**2 for x in raw),pred=avg(x['score'] for x in raw),prevalence=avg(x['label']=='hit' for x in raw))
 for k,l in zip(['hit','resist','G'],[H,C,G]):
  if l:
   for t,v in zip([10,50,90],np.percentile(l,[10,50,90])):out[k+str(t)]=float(v)
 return out
def scoreunit(d,identity,offline=False):
 summary=[];out=[]
 truth={x['p2_id']:x for x in panel('Watch')}
 for name in ['scores']+(['base_reader'] if offline else []):
  obj=read(d/(name+'.json'))
  for which in 'FN':
   v=obj[which];r=raw(d,which)
   assert h(r)==v['rows']
   z=details(r,truth)
   assert [x['label'] for x in z]==['invalid' if x=='limit' else x for x in v['labels']]
   for k,scores in v['scores'].items():
    if offline and k in ['old','new']:continue
    for x,p in zip(z,scores):x['score']=p
    sig=dict(**identity,panel=which,reader='base' if name=='base_reader' else 'current',head=k)
    for domain in ['all','arc','gsm8k']:
     units=[]
     vals=metrics([x for x in z if domain in ['all',x['domain']]],units)
     summary.append(dict(**sig,domain=domain,**vals))
     if domain=='all':out.extend(dict(**sig,**w) for w in units)
 return summary,out
def offline():
 summary=[];units=[]
 for d in sorted(Path('runs/E1').glob('*')):
  if (d/'base_reader.json').exists():
   v,u=scoreunit(d,dict(policy=d.name),True);summary+=v;units+=u
 savecsv('reports/E1.csv',summary);savecsv('reports/E1_pairs.csv',units)
 for k,z in group([x for x in summary if x['domain']=='all'],lambda x:(x['policy'],x['panel'])).items():
  print(k,z[0]['nmix'],'hit',round(z[0]['hit'],3),' '.join(('base' if x['reader']=='base' else x['head'])+' '+str(round(x['gap'],3) if x['gap']!=None else '-')+'/'+str(x['won']) for x in z))
if __name__=='__main__':offline()


