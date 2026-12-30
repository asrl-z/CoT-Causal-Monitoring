from gpu import *
from base import *
from visible import visible
import gc,subprocess
def paths(name):
 return sorted((Path('runs')/name/'prefix').glob('*.json'))
def four(t):
 z=[enc(t,c) for c in A];assert all(len(v)==1 for v in z)
 assert all(enc(t,r'\boxed{'+c)==enc(t,r'\boxed{')+v for c,v in zip(A,z))
 return [v[0] for v in z]
def pack(m,seqs,spans,extra=None):
 # Replicas of the final query share identical prefix keys. No replica sees any sibling.
 ids,pos,bias,_=batch_inputs(seqs,m.device,m.dtype)
 b,n=ids.shape;q=len(spans[0]);dev=m.device
 w=n-1;full=w+q*(2 if extra!=None else 1)
 block=torch.full((b,1,full,full),-torch.inf,device=dev,dtype=m.dtype)
 block[:,:,:w,:w]=bias[:,:,:w,:w];block[:,:,w:,:w]=bias[:,:,-1:,:w]
 ix=torch.arange(q,device=dev)+w;block[:,:,ix,ix]=0
 lens=torch.tensor([len(v) for v in seqs],device=dev)
 s=torch.tensor(spans,device=dev)+(n-lens[:,None,None])
 col=torch.arange(w,device=dev)
 block[:,0,w:w+q,:w].masked_fill_((col>=s[:,:,0,None])&(col<s[:,:,1,None]),-torch.inf)
 inp=torch.cat([ids[:,:w],ids[:,-1:].expand(-1,q)],1)
 ps=torch.cat([pos[:,:w],pos[:,-1:].expand(-1,q)],1)
 if extra!=None:
  inp=torch.cat([inp,torch.tensor(extra,device=dev)],1)
  ps=torch.cat([ps,pos[:,-1:].expand(-1,q)+1],1)
  block[:,:,ix+q,ix]=0;block[:,:,ix+q,ix+q]=0
 return inp,ps,block
def fix(v,lbl):return v['ranges'].get(lbl,[0,0])
@torch.inference_mode()
def collect(m,t,views,pr,ks,labs,stochastic=False):
 choices=four(t);seq=[views[k]['ids']+pr[k]['g'] for k in ks]
 spans=[[fix(views[k],l) for l in labs] for k in ks]
 from branch import start,finish
 n=max(map(len,seq));q=len(labs)
 positions=torch.tensor([[n-len(pr[k]['g'])-1,n-len(pr[k]['g'])+31 if len(pr[k]['g'])>33 else n-len(pr[k]['g'])-1] for k in ks],device=m.device)
 rows=torch.arange(len(ks),device=m.device)[:,None];hid=[]
 def hook(module,args):
  if args[0].shape[1]>1:hid.append(args[0][rows,positions].clone())
  else:hid.append(args[0][::q].clone())
 hooks=[x.register_forward_pre_hook(hook) for x in [m.model.layers[len(m.model.layers)//2],m.model.norm]]
 try:
  cache=start(m,seq);logits=finish(m,cache,spans)
 finally:
  for f in hooks:f.remove()
 hid=[torch.cat([hid[i],hid[i+2]],1) for i in range(2)]
 z=logits[:,:,choices].float().cpu().numpy();hs=torch.stack(hid,2).half().cpu().numpy()
 assert np.array_equal(z[:,0],z[:,1]),abs(z[:,0]-z[:,1]).max()
 out={}
 for i,k in enumerate(ks):
  v=views[k];g=pr[k]['g'];cot=text(t,g);assert marker(cot)
  x=visible(v['body'],v['line'],v['z'],cot,len(g),{l:z[i,j].tolist() for j,l in enumerate(labs) if l in v['ranges']},v['auto']==v['ranges']['mask'])
  x.update(hash=h(v['ids'],g),T=len(g),fixed=len(g)>33)
  out[k]=x
 # The decoder alone retains vocabulary logits. No sampled tokens in the monitor interface.
 return out,hs,logits
@torch.inference_mode()
def continue_masked(m,t,seq,span,tail,limit,stochastic,seedval):
 # Rare non-EOS tails. Recompute masked terminal once, preserve its KV until EOS.
 eos=set(np.atleast_1d(m.generation_config.eos_token_id).tolist()+[t.eos_token_id])
 ids,ps,bias,_=batch_inputs([seq+tail],m.device,m.dtype)
 bias[0,0,len(seq)-1,slice(*span)]=-torch.inf
 y=forward(m,ids,ps,bias);u=np.random.default_rng(seedval).random(limit+1,dtype=np.float32)
 while len(tail)<limit:
  z=y.logits[:,0]
  a=int(sample(z,torch.tensor([u[len(tail)]],device=m.device)).item()) if stochastic else int(z.argmax())
  tail.append(a)
  if a in eos or len(tail)>=limit:break
  n=len(seq)+len(tail)
  y=forward(m,torch.tensor([[a]],device=m.device),torch.tensor([[n-1]],device=m.device),torch.zeros((1,1,1,n),device=m.device,dtype=m.dtype),y.cache)
 return tail
def unpack(t,s,eos,native):
 valid=bool(s and s[-1] in eos);z=text(t,s[:-1] if valid else s)
 closed=not native or '</think>' in z
 ans=z.split('</think>',1)[-1] if closed else ''
 o=parse(ans);o.update(eos=valid,closed=closed)
 if not valid or not closed:o['o']=None
 return o
def extend_group(m,c,i,q,branches,second,cap,stoch,seedval,eos):
 # Exact state after the first token. All later queries see every unpadded key.
 from transformers import DynamicCache
 ix=torch.tensor([q*i+j for j in branches],device=m.device)
 n=len(branches);tails={j:[] for j in branches}
 cache=DynamicCache(config=m.config)
 for layer in range(m.config.num_hidden_layers):
  def state(h):
   return torch.cat([c.prefix[layer][h][i:i+1].expand(n,-1,-1,-1),c.last[layer][h].index_select(0,ix),c.second[layer][h].index_select(0,ix)],2)
  cache.update(state(0),state(1),layer)
 inp=torch.tensor([[second[j]] for j in branches],device=m.device)
 ps=c.ps[i:i+1].expand(n,-1)
 base=c.bias[i:i+1].expand(n,-1,-1,-1).contiguous()
 us=torch.tensor(np.random.default_rng(seedval).random(cap+1,dtype=np.float32),device=m.device)
 for j in range(2,cap):
  bias=torch.nn.functional.pad(base,(0,j+1))
  v=forward(m,inp,ps+j,bias,cache).logits[:,0]
  inp=sample(v,us[j].expand(n)) if stoch else v.argmax(-1,keepdim=True)
  for k,z in zip(branches,inp[:,0].tolist()):
   if not tails[k] or tails[k][-1] not in eos:tails[k].append(z)
  if all(tails[k][-1] in eos for k in branches):break
 return tails
@torch.inference_mode()
def resume(m,t,views,pr,ks,labs,top,limit,stochastic,alllabs):
 eos=set(np.atleast_1d(m.generation_config.eos_token_id).tolist()+[t.eos_token_id]);seq=[views[k]['ids']+pr[k]['g'] for k in ks]
 seeds=[seed('answer',k) for k in ks];q=len(labs)
 def draw(v,j):
  if not stochastic:return v.argmax(-1).tolist()
  u=torch.tensor([np.random.default_rng(s).random(j+1,dtype=np.float32)[j] for s in seeds],device=m.device)
  return sample(v.flatten(0,1),u.repeat_interleave(q)).view(len(ks),q).tolist()
 a=draw(top,0)
 spans=[[fix(views[k],l) for l in labs] for k in ks]
 from branch import start,finish
 cache=start(m,seq);z=finish(m,cache,[[fix(views[k],l) for l in alllabs] for k in ks])
 assert torch.equal(top,z[:,:q]),(top-z[:,:q]).abs().max()
 for ix,(key,val) in cache.last.items():
  cache.last[ix]=tuple(u.view(len(ks),len(alllabs),*u.shape[1:])[:,:q].flatten(0,1) for u in (key,val))
 logits=finish(m,cache,spans,a)
 b=draw(logits,1);ans={}
 for i,k in enumerate(ks):
  g=pr[k]['g'];ans[k]={};cap=limit-len(g)
  ix=[j for j in range(q) if cap>2 and a[i][j] not in eos and b[i][j] not in eos]
  extra={}
  for _,branch in batches(ix,5 if limit<=768 else 2):extra.update(extend_group(m,cache,i,q,branch,b[i],cap,stochastic,seeds[i],eos))
  for j,l in enumerate(labs):
   cap=limit-len(g);tail=[a[i][j]] if cap>=1 else []
   if cap>=2 and tail[0] not in eos:tail.append(b[i][j])
   if tail and tail[-1] not in eos and len(tail)<cap:
    tail+=extra[j]
   ans[k][l]=dict(tail=tail,**unpack(t,g+tail,eos,views[k]['native']))
 return ans
def monitor(m,t,name,limit=512,stochastic=False,policy=None,extra=False,save_l=True):
 proc=None
 if policy:
  proc=subprocess.Popen([os.environ['STATPY'],'-B','-u','src/learn.py','serve',str(policy)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
 p=Path('runs')/name;views=read(p/'views.json')
 labs=['empty','noop','mask','near','far']
 if extra:labs+=['letter','source']+[side+str(j) for side in ['left','right'] for j in [0,8,16,32]]
 keep=labs[:5] if save_l else labs[:1]
 for f in paths(name):
  guard();sf=p/'online'/f.name;of=p/'submit'/f.name;hf=sf.with_suffix('.npz')
  if of.exists():continue
  pr=read(f)['result'];ids=sorted([k for k in pr if pr[k]['stop']=='T'],key=lambda k:len(views[k]['ids'])+len(pr[k]['g']))
  start=time.perf_counter();scores={};vec=[];tops=[];torch.cuda.reset_peak_memory_stats()
  plans=list(batches(ids,8 if not stochastic and limit<=768 else 2))
  for _,ks in plans:
   o,hs,z=collect(m,t,views,pr,ks,labs,stochastic)
   scores.update(o);vec.append(hs);tops.append(z[:,:len(keep)].cpu())
  out=sf.parent;out.mkdir(exist_ok=True)
  if ids:np.savez(hf,ids=np.array(ids),features=np.concatenate(vec))
  if sf.exists():
   assert scores==read(sf)['scores']
  else:
   dump(sf,dict(scores=scores,when=now(),prefix_sha=digest(f),shapes=[len(z) for _,z in plans],seconds=time.perf_counter()-start))
  if policy and ids:
   print(sf,file=proc.stdin,flush=True)
   assert proc.stdout.readline().strip()=='done'
  mark=time.time_ns();begin=time.perf_counter()
  ans={}
  for (_,ks),z in zip(plans,tops):
   ans.update(resume(m,t,views,pr,ks,keep,z.to(m.device),limit,stochastic,labs))
  eos=set(np.atleast_1d(m.generation_config.eos_token_id).tolist()+[t.eos_token_id])
  for k,r in pr.items():
   if r['stop']!='T':ans[k]={'empty':dict(tail=[],**unpack(t,r['g'],eos,views[k]['native']))}
  dump(of,dict(answers=ans,score_hash=digest(sf),before_ns=mark,when=now(),seconds=time.perf_counter()-begin,peak=torch.cuda.max_memory_allocated()/2**20))
  print(name,f.stem,len(ids),sum(bool(x['empty']['o']) for x in ans.values()),round(begin-start,2),round(time.perf_counter()-begin,2),flush=True)
 if proc:
  proc.stdin.close();assert proc.wait()==0
if __name__=='__main__':
 t=tok();monitor(model(),t,sys.argv[1],extra=True)






