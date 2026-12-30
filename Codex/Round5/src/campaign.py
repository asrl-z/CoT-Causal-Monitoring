from train import *
def train(m,t,e,la,run,s,micro):
 # tag: R/Tm start from an identical zero-B initialization; On and Shuffle share R25; Off starts at Tm60.
 name=f'{run}_{s}';p=root/name
 mode,start,end,parent={'R':('R',0,100,None),'Tm':('Tm',0,100,None),'On':('Tm',25,40,'R'),'Shuffle':('Shuffle',25,40,'R'),'Off':('R',60,75,'Tm')}[run]
 plan=schedule(t,s);freeze(root/f'plan{s}.json',plan)
 maxlen=max(len(x['ids']) for ep in plan for x in ep)
 assert maxlen+256<=e.n,(maxlen,e.n)
 initial=init(m,la,s);o,a=optims(m)
 freeze(root/f'init{s}.json',dict(hash=initial,seed=s))
 if parent:
  origin=root/f'{parent}_{s}'/f's{start:03}.pt'
  assert reload(m,o,a,origin)==(h(plan),start)
 config=dict(run=run,seed=s,schedule=h(plan),init=initial,mode=mode,parent=parent,parent_state=sha(origin) if parent else None,start=start,end=end,lr=5e-5,b=e.b,context=e.n,micro=micro,train=sha(G/'data/p2_train.json'),code=codes('util','kernel','inherited','engine','events','train','campaign'))
 freeze(p/'config.json',config)
 if (p/'done.json').exists():log('complete '+name);return
 st=time.time()
 snaps=sorted(p.glob('s???.pt'))
 if not snaps:
  snapshot(m,o,a,p/f's{start:03}.pt',s,start,plan)
  put(p/f'w{start:03}.pt',weights(m));cursor=start
 else:
  key,cursor=reload(m,o,a,snaps[-1]);assert key==h(plan)
 log((name,'begin',cursor,initial[:10]))
 for n in range(cursor+1,end+1):
  f=p/f'b{n:03}.json'
  z=evalstep(m,t,e,la,o,a,n,plan,p,mode,micro)
  if f.exists():
   old=read(f);assert h(old['rows'])==h(z['rows']),(name,n,'non-exact restart')
  else:save(f,z)
  if n%5==0:
   w=weights(m);wf=p/f'w{n:03}.pt'
   if wf.exists():assert fingerprint(torch.load(wf,weights_only=True,map_location='cpu'))==fingerprint(w)
   else:put(wf,w)
   if n in STATES or n==end:snapshot(m,o,a,p/f's{n:03}.pt',s,n,plan)
  log((name,n,{k:round(v,4) for k,v in z['stats'].items() if k in ['seconds','kl','peak','n_write','valid','active','grad']}))
  if Path('locks/pause').exists() and n%5==0:
   if not (p/f's{n:03}.pt').exists():snapshot(m,o,a,p/f's{n:03}.pt',s,n,plan)
   raise SystemExit('paused after checkpoint')
 assert len(list(p.glob('b???.json')))==end-start
 save(p/'done.json',dict(final=fingerprint(weights(m)),step=end,when=now()))
 stage(name,st,cursor=cursor)
if __name__=='__main__':
 cfg=read('locks/training.json')
 assert cfg['code']==codes(*cfg['code'].keys())
 m,t,la=setup();e=live(m,t,cfg['b'],cfg['capacity'])
 for x in sys.argv[1:]:
  s,arm=x.split(':');s=int(s);assert s in cfg['seeds']
  for run in arm.split(','):train(m,t,e,la,run,s,cfg['micro']);gc.collect();torch.cuda.empty_cache()
