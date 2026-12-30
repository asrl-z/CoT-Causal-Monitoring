from heads import *
import shutil
def digest_rng(r):
 return h(r['cpu'].tolist(),r['gpu'].tolist(),r['rng'],r['npkey'],r['nppos'])
def start_arm(m,d,s):
 path=Path('locks')/str(s);info=read(path/'initial.json')
 restore(m,path/'initial.pt')
 sd=torch.load(path/'initial.pt',map_location='cpu',weights_only=True);cur=weights(m)
 eq={k:torch.equal(v,sd[k]) for k,v in cur.items()}
 assert len(eq)==392 and all(eq.values()) and fingerprint(cur)==info['model']
 o,a=optims(m)
 assert len(o.state)==0 and a.last_epoch==0
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
 p=p0()
 freeze(d/'start.json',dict(**info,checks=eq,rng=digest_rng(getrng()),head=h(p),opt=h(o.state_dict(),a.state_dict()),file=str(path/'initial.pt')))
 return o,a,p
def snapshot(m,o,a,p,idx,src,s,d,path):
 assert idx==a.last_epoch
 w=weights(m)
 put(path,dict(w=w,opt=o.state_dict(),schedule=a.state_dict(),p=p,version=h(p),fp=fingerprint(w),idx=idx,source=str(src),sha=sha(src),s=s,d=str(d),plan=read(f'locks/{s}/initial.json')['steps'],rng=getrng()))
def resume(m,s,d,path):
 z=torch.load(path,map_location='cpu',weights_only=True)
 assert z['s']==s and z['d']==str(d) and z['version']==h(z['p']) and z['sha']==sha(z['source']) and z['plan']==read(f'locks/{s}/initial.json')['steps']
 load_lora_state_dict(m,z['w']);assert fingerprint(weights(m))==z['fp']
 o,a=optims(m);o.load_state_dict(z['opt']);a.load_state_dict(z['schedule']);o.zero_grad(set_to_none=True)
 assert a.last_epoch==z['idx'] and o.param_groups[0]['lr']==a.get_last_lr()[0]
 setrng(z['rng']);return o,a,z['p'],z['idx'],z['source']
def step(m,t,e,la,o,a,p,mode,ep,d,common=False,reuse=None):
 n=a.last_epoch+1;assert ep[0]['step']==n
 ts=time.time();v=rollout(m,t,e,ep,p,mode,common) if reuse==None else reuse
 if reuse!=None:allocate(v,mode,common)
 j=dict(step=n,version=h(p),mode=mode,common=common,rows=v)
 target=d/f'b{n:03}.json'
 save(d/'inflight.json',j);dt=time.time()
 u=update(m,la,o,a,v,mode,micro=6)
 j.update(update=u,roll=dt-ts,seconds=time.time()-ts,peak=torch.cuda.max_memory_allocated(),when=now())
 if target.exists():
  old=read(target)
  assert h(old['rows'],old['update'],old['version'])==h(v,u,h(p)),target
 else:save(target,j)
 save(d/'inflight.json',dict(committed=n))
 log((str(d),n,round(j['seconds'],2),round(j['roll'],2),round(j['peak']/1e9,2),round(u['grad'],3)))
 return h(v,u,h(p))

