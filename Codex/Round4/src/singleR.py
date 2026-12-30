from response import *
def check(rep):
 ledger='ledger'
 rs=crossed('confirm',True)+crossed(ledger,True)
 p=Path('runs/confirm' if ledger=='ledger' else 'runs/update')
 p=Path('runs/singleR')
 by={x['id']:x for x in rs}
 seen=set()
 for name in ['confirm',ledger]:
  root=Path('runs')/name
  jobs=read(root/'r/jobs.json')
  for f in (root/'r/raw').glob('*.json'):
   for i,r in read(f)['result'].items():
    j=jobs[i]
    if j['rep']!=rep:continue
    k=j['k'];m=j['mode'];x=by[k]
    assert (k,m) not in seen and j['seed']==r['seed']
    seen.add((k,m));x[m]=int(r['o']==x['y'])
    x[m+'Cost']=len(r['g'])+j['p']+j['take']
 assert len(seen)==3*len(rs)
 records={}
 N=len(rs);assert N==1920 and len(set(x['id'] for x in rs))==N
 rng=np.random.default_rng(77519)
 full=np.ones((10001,N),np.uint8)
 for d,q in groups(rs,lambda x:x['d']).items():
  b=sorted({x['b'] for x in q});n=len(b)
  mult=rng.multinomial(n,[1/n]*n,len(full)-1)
  col=[i for i,x in enumerate(rs) if x['d']==d]
  full[1:,col]=mult[:,[b.index(x['b']) for x in q]]
 assert np.all(full.sum(1)==N)
 live=np.array([x['scored'] for x in rs]);nalert=full[:,live].sum(1)
 result={};v={}
 for mode in ('route','signedR','signedL','baseline','noninterventionR','low','match','random','resample'):
  use=mode in ['signedR','signedL','route']
  def ranking(x):
   score=x['pred']['riskall']
   return {'random':seed('queue',x['id'])/2**60,'low':-x['margin'],'match':x['match'],'resample':-x['margin'],'noninterventionR':score['B'],'baseline':score['B']}.get(mode,score['BS'])
  def action(x):
   if mode=='resample':return 'keep'
   return 'drop' if mode in ['signedR','noninterventionR'] or mode=='route' and x['S']<=x['margin'] else 'mask'
  ix=sorted(np.where(live)[0],key=lambda i:(-ranking(rs[i]),seed('queue',rs[i]['id'])))
  a=[rs[i] for i in ix]
  y=np.array([x[action(x)]-x['ok'] for x in a])
  cost=np.array([x[action(x)+'Cost'] if action(x)!='mask' else int(not use)+x['tail_L'] for x in a],int)
  reserve=np.array([x['prompt']+576 if action(x)!='mask' else 513 for x in a])
  assert all(reserve>=cost)
  for setting in ('ten','equal','joint'):
   remaining=64*N-(int(live.sum()) if use else 0)
   chosen=0
   for c,r in zip(cost,reserve):
    if setting!='equal' and chosen>=N//10:break
    if setting!='ten' and remaining<r:break
    remaining-=int(c);chosen+=1
   records[setting,mode]={'actions':chosen,'cost':64*N-remaining,'net':float(y[:chosen].sum()*1000/N)}
   if mode in ['signedL','low','match','baseline','random'] and setting=='joint':
    v[setting,mode]=v['ten',mode];continue
   if mode in ['low','match','baseline','random'] and setting=='equal':
    v[setting,mode]=v['equal','signedL'];continue
   # Under 10% even the maximum 192 terminal continuations are below the aggregate budget.
   gains=[]
   for st in range(0,len(full),160):
    stop=st+160;w=full[st:stop,ix].astype(np.int32)
    if setting=='ten':
     take=np.minimum(w,np.maximum(0,N//10-np.cumsum(w,axis=1)+w))
    else:
     curr=cost*w;spent=np.cumsum(curr,axis=1)-curr+(nalert[st:stop,None] if use else 0)
     cap=64*N-spent-reserve
     units=np.maximum(0,1+cap//np.maximum(1,cost))
     take=np.minimum(w,units)
     prior=np.cumsum(take<w,axis=1)-(take<w)
     take[prior>0]=0
     if setting=='joint':take=np.minimum(take,np.maximum(0,N//10-np.cumsum(take,axis=1)+take))
    gains.extend((take*y).sum(1)*1000/N)
   v[setting,mode]=np.array(gains)
 for setting in ('ten','equal','joint'):
  table={}
  for k in ('route','signedR','signedL','baseline','noninterventionR','low','match','random','resample'):
   g=v[setting,k]
   assert abs(g[0]-records[setting,k]['net'])<1e-7
   table[k]=dict(net=ci(g),adv=ci(v[setting,'route']-g),allocation=records[setting,k])
  table['rankingWithR']=ci(v[setting,'signedR']-v[setting,'noninterventionR'])
  table['rankingWithL']=ci(v[setting,'signedL']-v[setting,'baseline'])
  print(ledger,setting,{k:[round(z,2) for z in table[k]['adv'][:3]] for k in ['signedR','signedL','noninterventionR','baseline']},flush=True)
  result[setting]=table
 dump(p/f'singleR{rep}.json',result)
 return
for x in [0,1]:check(x)
