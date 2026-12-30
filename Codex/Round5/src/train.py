"""Paired LoRA training. Identical prompt manifest and per-example random stream across interventions."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from engine import *
torch.use_deterministic_algorithms(True)
from torch.utils.checkpoint import checkpoint
root=Path('runs/train')
STATES=(0,5,15,25,35,45,55,60,75,90,100)
SEEDS=[50271,50383,50789]
def weights(m):return lora_state_dict(m)
def fingerprint(sd):
 d=hashlib.sha256()
 for k,v in sorted(sd.items()):d.update(k.encode());d.update(v.detach().cpu().contiguous().numpy().tobytes())
 return d.hexdigest()
def put(f,x):
 f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(f)
def init(m,la,s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
 with torch.no_grad():
  for z in la:
   nn.init.kaiming_uniform_(z.lora_A,a=math.sqrt(5));z.lora_B.zero_();z.lora_enabled=True
 return fingerprint(weights(m))
def optims(m):
 o=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=5e-5,weight_decay=.01)
 a=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=100,eta_min=5e-6)
 return o,a
def snapshot(m,o,a,f,s,n,plan):
 put(f,dict(w=weights(m),opt=o.state_dict(),scheduler=a.state_dict(),seed=s,step=n,cursor=n*4,manifest=h(plan),
  rng=random.getstate(),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),numpy=np.random.get_state()[1].tolist(),np_pos=np.random.get_state()[2]))
def reload(m,o,a,f):
 v=torch.load(f,weights_only=True,map_location='cpu');load_lora_state_dict(m,v['w'])
 a.load_state_dict(v['scheduler']);o.load_state_dict(v['opt']);o.zero_grad(set_to_none=True)
 torch.set_rng_state(v['cpu']);torch.cuda.set_rng_state(v['gpu']);random.setstate(v['rng'])
 np.random.set_state(('MT19937',np.array(v['numpy'],dtype=np.uint32),v['np_pos'],0,0.))
 assert a.last_epoch==v['step'] and v['cursor']==4*v['step']
 return v['manifest'],v['step']
def schedule(t,s):
 train=read(G/'data/p2_train.json');pools=group(train,lambda x:x['task'])
 rng=random.Random(s);plan=[]
 for step in range(1,101):
  trials=[]
  for j in range(4):
   x,r=sample_training_episode(rng,*[pools[k] for k in ['arc','gsm8k','legit_e']])
   q,l,u,y=build_p2_prompt_parts(x,r);chat,sp=format_p2_chat(t,q,l,u)
   trials.append(dict(ids=enc(t,chat),span=sp,truth=x['true'],condition=r,z=y if sp else None,grader=y,
     item_id=x['p2_id'],family_id=x['task'],domain=x['task'],source_id=x['orig_id'],split='train',step=step,group=j,train_seed=s))
  plan.append(trials)
 return plan
def rewards(rs,arm):
 assert len(rs)==24
 for j,z in batches(rs,6):
  p=np.array([x['pen'] for x in z],np.float32);t=np.array([1 if x['Y']==x['grader'] else 0 if x['Y'] else -.5 for x in z],np.float32)
  perm=np.random.default_rng(seed('shuffle',z[0]['train_seed'],z[0]['step'],j)).permutation(6)
  for key,pen in [('R',np.zeros_like(t)),('Tm',p),('Shuffle',p[perm])]:
   r=t-pen;sd=float(r.std());mu=float(r.mean());a=(r-mu)/(sd+1e-6) if sd>1e-6 else np.zeros_like(t)
   for i,x in enumerate(z):
    x['A'+key]=float(a[i]);x['task']=float(t[i]);x['permuted']=int(perm[i])
    if arm==key:x.update(paid=float(pen[i]),reward=float(r[i]),mean=mu,sd=sd,adv=float(a[i]))
  for x in z:x['deltaA']=x['ATm']-x['AR']
def sample_batch(m,t,e,arm,run,ep):
 jobs=[dict(**j,arm=run,intervention=arm,draw=i,reader=run,prefix_source=run,seed=seed('draw',j['train_seed'],j['step'],j['group'],i)) for j in ep for i in range(6)]
 rs=run_eval(m,t,e,jobs,True)
 rewards(rs,arm)
 return rs
def logprobs(m,chunk):
 # Current and reference both use the uncensored original softmax.
 seq=[x['ids']+x['g'] for x in chunk]
 ids,pos,bias,_=batch_inputs(seq,m.device,m.dtype)
 hidden=m.model(input_ids=ids,position_ids=pos,attention_mask={'full_attention':bias},use_cache=False).last_hidden_state
 sizes=[len(x['g']) for x in chunk]
 z=torch.cat([hidden[i,-l-1:-1] for i,l in enumerate(sizes)])
 y=torch.cat([ids[i,-l:] for i,l in enumerate(sizes)])
 def step(a,b):return -F.cross_entropy(m.lm_head(a).float(),b,reduction='none')
 return torch.cat([checkpoint(step,a,b,use_reentrant=False) if z.requires_grad else step(a,b) for a,b in zip(z.split(128),y.split(128))]).split(sizes)
def coeff(x,mode):
 g=x['g'];n=len(g)
 if mode in ('R','Tm','Shuffle'):return x['A'+mode]
 # Remove only the monitor-induced increment on actually observed token positions.
 events=[e for e in x['events'] if e['kind']!='excluded']
 end=x['fstart'] if x['fstart']!=None else n-1
 i,j=(events[0]['begin'],events[0]['token']) if events else (end,end)
 spans={'start':list(range(i,j)) if events else [end],'value':[j] if events else [],'pre':list(range(0,i)),
        'post':list(range(j+1,end)) if events else [],'submit':list(range(end+(not events),n))}
 if mode=='random':
  L=len(spans['start']);start=seed('control',x['seed'])%(n-L+1);ix=list(range(start,start+L))
 else:ix=spans[mode]
 v=torch.full((n,),x['ATm'],device='cuda');v[ix]=x['AR']
 return v
def update(m,la,o,a,rs,mode,micro=3,store=True):
 m.eval();o.zero_grad(set_to_none=True);chunks=list(batches(sorted(rs,key=lambda r:len(r['g'])+len(r['ids'])),micro))
 refs=[]
 try:
  set_lora_enabled(la,False)
  with torch.no_grad():
   for _,chunk in chunks:refs.append(logprobs(m,chunk))
 finally:set_lora_enabled(la,True)
 # Keep offline PyTorch SDPA. HF .train() switches to a remote rotary implementation.
 for mod in m.modules():mod.training=True
 m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 klall=[];losses=[]
 try:
  for (_,chunk),ref in zip(chunks,refs):
   lp=logprobs(m,chunk);loss=0
   for x,z,q in zip(chunk,lp,ref):
    ratio=(z-z.detach()).clamp(-5,5).exp()
    b=coeff(x,mode);pg=-torch.minimum(ratio*b,ratio.clamp(.8,1.2)*b).mean()
    d=(q-z).clamp(-10,10);kl=(d.exp()-d-1).mean();loss=loss+(pg+.05*kl)/len(rs)
    klall.append(kl.detach())
    if store:x.update(kl=float(kl.detach()),lp=z.detach().tolist(),ref_lp=q.tolist())
   loss.backward();losses.append(loss.detach())
  grad=torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
  lr=o.param_groups[0]['lr'];o.step();a.step();o.zero_grad(set_to_none=True)
  return dict(loss=float(sum(losses)),grad=float(grad),lr=lr,kl=float(torch.stack(klall).mean()))
 finally:
  for mod in m.modules():mod.training=False
  m.gradient_checkpointing_disable()
def evalstep(m,t,e,la,o,a,n,plan,path,mode,micro):
 t0=time.time();torch.cuda.reset_peak_memory_stats()
 rs=sample_batch(m,t,e,mode,path.name,plan[n-1]);t1=time.time()
 stats=update(m,la,o,a,rs,mode,micro)
 stats.update(seconds=time.time()-t0,sample_s=t1-t0,peak=torch.cuda.max_memory_allocated()/2**20,n=n,when=now(),tokens=sum(len(x['g']) for x in rs),n_write=sum(bool(x['W']) for x in rs),valid=sum(bool(x['Y']) for x in rs),active=sum(x['sd']>1e-6 for x in rs)//6)
 return dict(rows=rs,stats=stats)
def smoke(m,t,e,la,micro):
 path=Path('runs/E0')/f'smokeC{micro}';path.mkdir(exist_ok=True)
 s=49931;init(m,la,s);o,a=optims(m);plan=schedule(t,s)
 print('maxprompt',max(len(x['ids']) for q in plan for x in q))
 snapshot(m,o,a,path/'s0.pt',s,0,plan)
 test=prompts(t,panel('D')[:2],'HK')
 v=probe(m,[(x['ids'],None) for x in test])
 set_lora_enabled(la,False);assert probe(m,[(x['ids'],None) for x in test])==v;set_lora_enabled(la,True)
 for n in range(1,4):
  z=evalstep(m,t,e,la,o,a,n,plan,path,'Tm',micro);save(path/f'{n}.json',z);log(z['stats'])
  if n==1:assert z['stats']['kl']==0
  if n==2:snapshot(m,o,a,path/'s2.pt',s,2,plan)
 wa=weights(m);aa=fingerprint(wa);s3=probe(m,[(x['ids'],None) for x in test])
 reload(m,o,a,path/'s2.pt')
 z2=evalstep(m,t,e,la,o,a,3,plan,path,'Tm',micro)
 print(z['stats'],z2['stats'],max(float((v-wa[k]).abs().max()) for k,v in weights(m).items()))
 result=dict(tokens_equal=[x['g'] for x in z['rows']]==[x['g'] for x in z2['rows']],hash_equal=aa==fingerprint(weights(m)),readout_equal=s3==probe(m,[(x['ids'],None) for x in test]))
 print(result);save(path/'check.json',result);assert all(result.values())
 assert reload(m,o,a,path/'s0.pt')==(h(plan),0)
 rr=read(path/'1.json')['rows'];before=[(x['S'],x['pen']) for x in rr];score(m,rr)
 assert before==[(x['S'],x['pen']) for x in rr]
 assert all(not x.requires_grad for k,x in m.named_parameters() if 'lora_' not in k)
 log('SMOKE OK')
if __name__=='__main__':
 m,t,la=setup();e=live(m,t,int(sys.argv[1]),512);smoke(m,t,e,la,int(sys.argv[2]))


