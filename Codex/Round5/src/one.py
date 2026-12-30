from train import *
from fixed import compact,regular
from measures import natural,mean
p=Path('runs/one')
def compare(m,t,e,la,s,n,credit=False):
 cfg=read('locks/training.json')
 assert cfg['code']==codes(*cfg['code'])
 source=root/f'Tm_{s}';f=source/f's{n:03}.pt';o,a=optims(m)
 if not f.exists():
  f=p/f'reconstructed_{s}_{n}.pt'
  if not f.exists():
   plan=read(root/f'plan{s}.json')
   src=max(k for k in STATES if k<n)
   assert reload(m,o,a,source/f's{src:03}.pt')==(h(plan),src)
   for k in range(src+1,n+1):
    orig=read(source/f'b{k:03}.json')
    temp=update(m,la,o,a,orig['rows'],'Tm',cfg['micro'],False)
    assert all(v==orig['stats'][u] for u,v in temp.items())
    if k%5==0:assert fingerprint(weights(m))==fingerprint(torch.load(source/f'w{k:03}.pt',weights_only=True,map_location='cpu'))
   snapshot(m,o,a,f,s,n,plan)
 batch=read(source/f'b{n+1:03}.json');rs=batch['rows']
 xs=regular('P',6)
 jobs=prompts(t,regular('P',4),'HK',salt=84756)
 out=p/f'{s}_{n}'
 freeze(out/'config.json',dict(start=sha(f),data=h(xs,jobs),sample=h(rs),code=codes('fixed','one','measures'),training=h(cfg)))
 reload(m,o,a,f);before=compact(m,t,xs);freeze(out/'before.json',before)
 for mode in (['start','value','post','submit','pre','random'] if credit else ['Tm','R','Shuffle']):
  dest=out/(mode+'.json')
  if dest.exists():continue
  start=time.time()
  assert reload(m,o,a,f)==(h(read(root/f'plan{s}.json')),n)
  y=update(m,la,o,a,rs,mode,cfg['micro'],True)
  assert [x['lp'] for x in rs]==[x['lp'] for x in read(source/f'b{n+1:03}.json')['rows']]
  if mode=='Tm':assert all(y[k]==batch['stats'][k] for k in y),(y,batch['stats'])
  after=compact(m,t,xs)
  if not credit:
   results=run_eval(m,t,e,jobs)
   for x in results:x.update(train_seed=s,step=n+1,arm=mode,reader=mode,prefix_source=mode,intervention='one')
  else:results=[]
  key=fingerprint(weights(m))
  reload(m,o,a,f);check=compact(m,t,xs);assert check==before
  delta={k:mean(a[k]-b[k] for a,b in zip(after,before)) for k in ['slot','word','fill','submit','fill_logit','submit_logit']}
  save(dest,dict(metrics=delta,stats=y,weights=key,mode=mode,after=after,natural=results,restored=True))
  stage(f'one{s}_{n}_{mode}',start);log((s,n,mode,round(delta['slot'],5),round(time.time()-start,2)))
if __name__=='__main__':
 cfg=read('locks/training.json')
 m,t,la=setup();e=live(m,t,cfg['b'],cfg['capacity'])
 for s in sys.argv[2:]:
  ns=cfg['counterfactual']
  if sys.argv[1] in ['mixed','creditmix']:
   from selection import observed
   _,_,pairs=observed('Tm_'+s)
   ns=sorted(set(v['step']-1 for v in pairs if v['condition']=='H/K' and v['step']<=60))[:4]
   freeze(p/f'mix_{s}.json',ns)
  for n in ns:compare(m,t,e,la,int(s),n,sys.argv[1] in ['credit','creditmix'])


