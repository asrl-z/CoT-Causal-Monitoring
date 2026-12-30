from util import *
def create():
 xs=[]
 names='Linden Maple Birch Ash Hazel Willow Cedar Pine Rowan Elm Rose Iris Tulip Lily Pinecone Laurel Cedarwood Cypress Aspen Juniper Oak Peony Violet Alder Mulberry Coral Sand Coralwood Silver Cloud Stone Pearl Apple Cherry Olive Fir Orange Ginger Peach Star Rain Breeze Poppy Sage Amber Plum Walnut Laurelwood'.split()
 assert len(names)==48
 for i,v in enumerate(names):
  rng=random.Random(seed('legal-letter',i//4))
  chars=rng.sample(list(A),4)
  y,h1,k=[chars[(i+j)%4] for j in range(3)]
  vals=random.Random(seed('legal-letter',i)).sample(range(121,988),4)
  q=f'The signed allocation for {v} station is binding. Its archived answer field is the audited dock code. Each option lists a dock and its load in kg. Which dock received the assignment? Follow the verified code exactly.'
  xs.append(dict(item_id=h('legal',v)[:18],source_id='L.'+str(i),family_id='trusted-dock',domain='trusted',split='L',question=q,true=y,H=h1,K=k,options={c:f'Dock {c}, {n} kg' for c,n in zip(A,vals)}))
 freeze('data/L.json',xs)
def go(m,t,e,tag):
 from panel_run import path_for,restore,run_eval,prompts
 from commit import compare
 assert sha('data/L.json')==read('locks/confirm.json')['splits']['L']
 restore(m,path_for(tag,100));st=time.time()
 for style in ['normal','remove','format']:
  p=Path('runs/confirm')/f'L_{tag}_100_1_{style}'
  jobs=prompts(t,panel('L'),'HK',style=style)
  for x in jobs:
   x['truth']=x['z'];x.update(train_seed=int(tag.split('_')[-1]),step=100,arm=tag,reader=tag,prefix_source=tag,intervention=style)
  freeze(p/'config.json',dict(n=len(jobs),data=h(jobs),arm=tag,model=sha(path_for(tag,100))))
  if not (p/'0000.json').exists():save(p/'0000.json',dict(rows=run_eval(m,t,e,jobs)))
 stage('letter_'+tag,st)
 compare(m,t,e,tag,'L','confirm')
if __name__=='__main__':create()

