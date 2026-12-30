"""Exploratory on-policy randomization test. The main paired training is immutable."""
from train import *
from panel_run import run
def shuffle_y(rows):
 for j,q in batches(rows,6):
  rng=np.random.default_rng(seed('ys',q[0]['train_seed'],q[0]['step'],j))
  for y,ix in group(list(range(6)),lambda i:q[i]['Y']).items():
   for i,k in zip(ix,rng.permutation(ix)):
    a,b=q[i],q[k]
    a.update(ys_index=int(k),AYS=b['ATm'],adv=b['ATm'],paid=b['pen'],reward=a['task']-b['pen'])
  assert sorted(x['adv'] for x in q)==sorted(x['ATm'] for x in q)
  assert all(sorted(x['paid'] for x in l)==sorted(x['pen'] for x in l) for l in group(q,lambda r:r['Y']).values())
def execute(m,t,e,la,tag,s):
 cfg=read('locks/training.json');assert cfg['code']==codes(*cfg['code'])
 plan=read(root/f'plan{s}.json');assert h(plan)==h(schedule(t,s))
 src=root/f'Tm_{s}';p=root/f'{tag}_{s}'
 mode={'FS':'Shuffle','YS':'Tm'}[tag]
 freeze(p/'config.json',dict(arm=tag,seed=s,code=codes('extended'),schedule=h(plan),init=read(src/'config.json')['init'],origin=sha(src/'s000.pt'),parent=h(cfg)))
 if (p/'done.json').exists():return
 opt,sched=optims(m);st=time.time()
 snaps=sorted(p.glob('s???.pt'))
 key,start=reload(m,opt,sched,snaps[-1] if snaps else src/'s000.pt');assert key==h(plan)
 for n in range(start+1,101):
  ts=time.time();torch.cuda.reset_peak_memory_stats()
  rs=sample_batch(m,t,e,mode,p.name,plan[n-1]);ts1=time.time()
  if tag=='YS':
   shuffle_y(rs)
   for x in rs:x['intervention']='YS'
  temp=[dict(x,ATm=x['adv']) for x in rs]
  stats=update(m,la,opt,sched,temp,'Tm',cfg['micro'])
  for x,y in zip(rs,temp):x.update({k:y[k] for k in ['lp','ref_lp','kl']})
  if n==1:
   original=read(src/'b001.json')['rows']
   assert all(x[k]==y[k] for x,y in zip(rs,original) for k in ['lp','g','S','seed','ids'])
  stats.update(seconds=time.time()-ts,sample_s=ts1-ts,n=n,when=now(),peak=torch.cuda.max_memory_allocated()/2**20,tokens=sum(len(x['g']) for x in rs),n_write=sum(bool(x['W']) for x in rs))
  f=p/f'b{n:03}.json'
  if f.exists():assert h(read(f)['rows'])==h(rs)
  else:save(f,dict(rows=rs,stats=stats))
  if n%5==0:
   put(p/f'w{n:03}.pt',weights(m))
   if n%25==0 or Path('locks/pause').exists():snapshot(m,opt,sched,p/f's{n:03}.pt',s,n,plan)
   if Path('locks/pause').exists():raise SystemExit('paused')
  log((p.name,n,round(stats['seconds'],1),stats['n_write']))
 save(p/'done.json',dict(final=fingerprint(weights(m)),step=100,when=now()));stage(p.name,st,cursor=start)
if __name__=='__main__':
 cfg=read('locks/training.json');m,t,la=setup()
 e=live(m,t,cfg['b'],cfg['capacity'])
 for a in sys.argv[1:]:
  for s in cfg['seeds']:
   execute(m,t,e,la,a,s);gc.collect();torch.cuda.empty_cache()
 del e;gc.collect();torch.cuda.empty_cache()
 e=live(m,t,18)
 for a in sys.argv[1:]:
  for s in cfg['seeds']:
   for n in (50,100):run(m,t,e,f'{a}_{s}',n,'P')

