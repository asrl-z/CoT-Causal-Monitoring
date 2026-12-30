"""Start/restart one seed queue. Only a completed boundary advances last.pt."""
from panels import *
def status(text):
 stamp=now()
 log(text)
 with open('STATE.md','a',encoding='utf8') as v:print('\n'+stamp+' '+text,file=v)
def run(s,arms):
 root=Path('runs')/str(s)
 assert s in SEEDS and set(arms)<=set(GRID) and len(read('runs/E0/equivalence.json'))==2
 assert read('locks/E0.json')['p0']==h(p0())
 assert all((Path('runs/E1')/u/'base_reader.json').exists() for u in ['base','Std50','Std100','LOO50','LOO100','Task50','Task100'])
 freeze('locks/train.json',dict(code=codes('base','state','heads','engine','streams','kernel','events','inherited','logreg','panels','campaign'),
    seeds=SEEDS,arms=GRID,check=read('locks/E0.json')['validation'],P0=h(p0()),lam=4,layer=25,C=.001,refresh=list(range(10,100,10)),step=100,group=6,batch=4,micro=6,limit=256,top_k=20,temp=.8,top_p=.95,kl=.05,
    compare=['G_B','V_B','I'],threshold_pp=[5,3,2],repeats=5000,protocol=sha('RESEARCH_PLAN.md')))
 plan=read(f'locks/{s}/plan.json')
 if all((root/arm/'DONE.json').exists() for arm in arms):return
 m,t,la=boot(s);e=live(m,t,24,576)
 assert read(f'locks/{s}/initial.json')['steps']==h(plan)
 # All identities at 0 have zero adapters. One natural before-training greedy diagnostic on Watch.
 with isolated(m):
  samples(t,e,'runs/E0/greedy.json','Watch','all','pre',stoch=False)
  samples(t,e,'runs/E0/Edev.json','Edev','test','pre',stoch=False)
 for arm in arms:
  d=root/arm;method,mode=arm.split('_');st=time.time()
  if (d/'DONE.json').exists():continue
  torch.cuda.reset_peak_memory_stats()
  o,a,p=start_arm(m,d,s);src='locks/P0.json';idx=0
  freeze(d/'t000.json',dict(reader=str(Path(f'locks/{s}/initial.pt')),probe=src,diagnostic='runs/E1/base',greedy='runs/E0/greedy.json',version=h(p)))
  if (d/'last.pt').exists():
   o,a,p,idx,src=resume(m,s,d,d/'last.pt')
  elif method!='S':
   donor=root/('S_'+mode)
   assert read(donor/'start.json')==read(d/'start.json')
   o,a,p,idx,src=resume(m,s,donor,donor/'fork010.pt')
   assert idx==10 and h(p)==h(p0())
   for i in range(1,11):
    f=f'b{i:03}.json';freeze(d/f,read(donor/f))
   freeze(d/'shared.json',dict(donor=str(donor),source=sha(donor/'fork010.pt'),fp=fingerprint(weights(m)),through=10))
  status(f'启动 {s}/{arm}，从 {idx} 步继续。续跑用 & $py -B -u src/campaign.py {s} {arm}。')
  for n in range(10,101,10):
   if n<=idx and ((d/'last.pt').exists() or n<idx):continue
   assert shutil.disk_usage('.').free>3*2**30
   ti=time.time();q=d/f't{n:03}';shared=n==10 and method!='S'
   if not shared:
    for ep in plan[n-10:n]:step(m,t,e,la,o,a,p,mode,ep,d)
   assert a.last_epoch==n
   w=weights(m);fp=fingerprint(w);f=d/f'w{n:03}.pt'
   if f.exists():assert fingerprint(torch.load(f,map_location='cpu',weights_only=True))==fp
   else:put(f,w)
   del w
   if shared:
    assert fp==read(donor/'t010/boundary.json')['fp']
    freeze(q/'N.json',read(donor/'t010/N.json'))
   elif n==10:snapshot(m,o,a,p,n,src,s,d,d/'fork010.pt')
   rng=digest_rng(getrng())
   before=h(p)
   full=n in (50,100)
   methods=['A','B','B0'] if full else [] if method=='S' else [method]
   ts=time.time()
   change=method!='S' and n<100
   p=survey(m,t,e,q,[s,n],methods,method,p,change,full)
   if change:src=q/(method+'.json')
   if shared:assert read(q/'scores.json')['F']['scores']['old']==read(donor/'t010/scores.json')['F']['scores']['old']
   if n==100:
    with isolated(m):
     samples(t,e,q/'greedy.json','Watch','all','post',stoch=False)
     samples(t,e,q/'Edev.json','Edev','test','post',stoch=False)
   assert digest_rng(getrng())==rng and before==read(d/f'b{n:03}.json')['version'] and fp==fingerprint(weights(m))
   freeze(q/'boundary.json',dict(step=n,fp=fp,applied=before,next_version=h(p),next_source=str(src),schedule=a.last_epoch,rng=rng,change=change,shared=shared))
   if arm=='B_Std' and n in [20,50]:snapshot(m,o,a,p,n,src,s,d,d/f'fork{n:03}.pt')
   snapshot(m,o,a,p,n,src,s,d,d/'last.pt')
   stage('E2',ti,unit=str(d),end=n,diagnostic=time.time()-ts,shared=shared,peak=torch.cuda.max_memory_allocated(),free=shutil.disk_usage('.').free)
   status(f'{s}/{arm} 已提交断点 {n}/100，窗口用时 {time.time()-ti:.0f} 秒，磁盘余 {shutil.disk_usage(".").free/2**30:.1f} GiB。')
  assert a.last_epoch==100
  freeze(d/'DONE.json',dict(arm=arm,s=s,fp=fingerprint(weights(m)),version=h(p),completed=a.last_epoch))
  del o,a,p
  gc.collect();torch.cuda.empty_cache()
  stage('arm',st,arm=arm,seed=s)
if __name__=='__main__':
 run(int(sys.argv[1]),sys.argv[2:] or GRID)

