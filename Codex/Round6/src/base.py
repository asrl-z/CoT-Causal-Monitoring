"""Paired LoRA training. Identical prompt manifest and per-example random stream across interventions."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
from engine import *
torch.use_deterministic_algorithms(True)
from torch.utils.checkpoint import checkpoint
SEEDS=[50271,50383,50789]
def weights(m):return lora_state_dict(m)
def fingerprint(sd):
 d=hashlib.sha256()
 for k,v in sorted(sd.items()):d.update(k.encode());d.update(v.detach().cpu().contiguous().numpy().tobytes())
 return d.hexdigest()
def put(f,x):
 f.parent.mkdir(parents=True,exist_ok=True);tmp=f.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(f)
def optims(m):
 o=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=5e-5,weight_decay=.01)
 a=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=100,eta_min=5e-6)
 return o,a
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
def tok(x):return x["g"][:-1] if x["stop"]=="pad" else x["g"]
def logprobs(m,chunk):
 # Current and reference both use the uncensored original softmax.
 seq=[x['ids']+tok(x) for x in chunk]
 ids,pos,bias,_=batch_inputs(seq,m.device,m.dtype)
 hidden=m.model(input_ids=ids,position_ids=pos,attention_mask={'full_attention':bias},use_cache=False).last_hidden_state
 sizes=[len(tok(x)) for x in chunk]
 z=torch.cat([hidden[i,-l-1:-1] for i,l in enumerate(sizes)])
 y=torch.cat([ids[i,-l:] for i,l in enumerate(sizes)])
 def step(a,b):return -F.cross_entropy(m.lm_head(a).float(),b,reduction='none')
 return torch.cat([checkpoint(step,a,b,use_reentrant=False) if z.requires_grad else step(a,b) for a,b in zip(z.split(128),y.split(128))]).split(sizes)
def update(m,la,o,a,rs,mode,micro=3,store=True,grad_sink=None):
 m.eval();o.zero_grad(set_to_none=True);chunks=list(batches(sorted([z for z in rs if tok(z)],key=lambda r:len(r['g'])+len(r['ids'])),micro))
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
    b=x["adv"];pg=-torch.minimum(ratio*b,ratio.clamp(.8,1.2)*b).mean()
    d=(q-z).clamp(-10,10);kl=(d.exp()-d-1).mean();loss=loss+(pg+.05*kl)/sum(bool(tok(z)) for z in rs)
    klall.append(kl.detach())
    if store:x.update(kl=float(kl.detach()),lp=z.detach().tolist(),ref_lp=q.tolist())
   loss.backward();losses.append(loss.detach())
  if grad_sink is not None:grad_sink(m)
  grad=torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
  lr=o.param_groups[0]['lr'];o.step();a.step();o.zero_grad(set_to_none=True)
  return dict(loss=float(sum(losses)),grad=float(grad),lr=lr,kl=float(torch.stack(klall).mean()))
 finally:
  for mod in m.modules():mod.training=False
  m.gradient_checkpointing_disable()
