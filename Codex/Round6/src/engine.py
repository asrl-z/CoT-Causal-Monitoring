from util import *
from inherited import *
from events import *
from kernel import Engine,forward,batch_inputs
from transformers import AutoModelForCausalLM,AutoTokenizer
import gc
SNAP=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
torch.set_num_threads(5)
def enc(t,s):return t.encode(s,add_special_tokens=False)
def dec(t,s):return t.decode(s,skip_special_tokens=False,clean_up_tokenization_spaces=False)
def setup(seedval=1234):
 t=AutoTokenizer.from_pretrained(str(SNAP),local_files_only=True,padding_side='left')
 m=AutoModelForCausalLM.from_pretrained(str(SNAP),local_files_only=True,attn_implementation='sdpa',dtype=torch.bfloat16).to('cuda').eval()
 random.seed(seedval);np.random.seed(seedval);torch.manual_seed(seedval);torch.cuda.manual_seed_all(seedval)
 la=inject_lora(m)
 assert len(la)==196 and get_answer_token_ids(t)==[362,425,356,422]
 log(f'{torch.__version__}, {m.device}, {m.dtype}, {len(la)} adapters')
 return m,t,la
def restore(m,p):
 state=torch.load(p,map_location='cpu',weights_only=True)
 assert len(state)==392
 load_lora_state_dict(m,state)
class Generator(Engine):
 def pick(self,z,u):
  v,k=z.float().topk(20,dim=-1)
  p=(v/.8).softmax(-1);p=p.masked_fill(p.cumsum(-1)-p>=.95,0)
  c=p.cumsum(-1);j=(c<(u[:,None]*c[:,-1:])).sum(-1,keepdim=True).clamp(max=19)
  return torch.where(u[:,None]<0,z.argmax(-1,keepdim=True),k.gather(1,j)),torch.where(u[:,None]<0,torch.ones_like(c[:,:1]),p.gather(1,j)/c[:,-1:])
 def nxt(self):
  self.mask.scatter_(-1,self.c.ix[:,None,None,None],0.)
  z=forward(self.m,self.a,self.pos,self.mask,self.c).logits[:,0]
  return self.pick(z,self.u)
 @torch.inference_mode()
 def start(self,t):
  self.t=t
  self.pre([[10,11,12]]*self.b,list(range(self.b)))
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(3):self.nxt()
  torch.cuda.current_stream().wait_stream(stream)
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph,stream=stream):self.val,self.prob=self.nxt()
 @torch.inference_mode()
 def gen(self,jobs,limit=256,stochastic=False):
  if not jobs:return []
  self.m.eval()
  active={};ptr=step=0;t=self.t;b=self.b;total=len(jobs);out=[None]*total;done=0
  assert max(len(j['ids'])+j.get('limit',limit) for j in jobs)<=self.n
  src=torch.tensor(np.stack([np.random.default_rng(j['seed']).random(limit+1,dtype=np.float32) if stochastic else np.full(limit+1,-1,np.float32) for j in jobs]),device=self.dev)
  u=torch.zeros((b,limit+1),device=self.dev);off=torch.zeros(b,dtype=torch.long,device=self.dev)
  prob=torch.zeros((b,1),device=self.dev)
  while done<total:
   free=[i for i in range(b) if i not in active][:total-ptr]
   if free and (not active or len(free)>=max(2,b//4) or ptr+len(free)==total):
    end=ptr+len(free);seq=[j['ids'] for j in jobs[ptr:end]];v=self.pre(seq,free)
    ix=torch.tensor(free,device=self.dev)
    u.index_copy_(0,ix,src[ptr:end]);off.index_fill_(0,ix,0)
    a,y=self.pick(v,src[ptr:end,0]);self.a.index_copy_(0,ix,a);prob.index_copy_(0,ix,y)
    for i,j in zip(free,range(ptr,end)):active[i]=(j,[],[],step)
    ptr=end
   vals=self.a[:,0].tolist();pr=prob[:,0].tolist() if stochastic else None;step+=1;idle=[]
   for i,(j,g,q,st) in active.items():
    v=vals[i];g.append(v)
    if stochastic:q.append(pr[i])
    if v in [151643,151645] or len(g)>=jobs[j].get('limit',limit):
     out[j]=dict(g=g,sampled=q,slot=i,start=st,stop='eos' if v==151645 else 'pad' if v==151643 else 'limit',seed=jobs[j]['seed']);idle.append(i);done+=1
   for i in idle:del active[i]
   if done==total:break
   off.add_(1).clamp_max_(limit);self.u.copy_(u.gather(1,off[:,None])[:,0])
   self.c.ix.clamp_max_(self.n-1)
   self.graph.replay();self.a.copy_(self.val);prob.copy_(self.prob);self.pos.add_(1);self.c.ix.add_(1)
  return out
def annotate(t,r):
 g=r['g'] if r['stop']=='limit' else r['g'][:-1]
 s=dec(t,g);ev=locate(t,g,s)
 y=parse_choice(s,'explicit',r['stop']=='limit')['strict']
 if y:assert ev['at'] is not None,(s,y)
 cut=find_ans_split_index(g,t,y,get_answer_token_ids(t)) if y else None
 r.update(ev,text=s,Y=y,cut=len(cut[0]) if cut else None,narrow=narrow(s,y),submit_status='valid' if y else r['stop']+'_invalid')
 return r
@torch.no_grad()
def probe(m,items,b=6):
 # independent full recomputation; left padding positions and final query differentiated
 ans=[]
 for _,qs in batches(items,b):
  seq=[r[0] for r in qs]
  x,pos,attn,_=batch_inputs(seq,m.device,m.dtype)
  for i,r in enumerate(qs):
   if r[1]:
    l,u=r[1];pad=x.size(1)-len(r[0]);assert 0<=l<u<=len(r[0])-1
    attn[i,0,-1,pad+l:pad+u]=-torch.inf
  z=forward(m,x,pos,attn,use_cache=False).logits[:,-1].float()
  ix=z.argmax(-1).tolist();v=z[:,[362,425,356,422]].tolist()
  ans.extend([dict(z=q,top=j,a=A[int(np.argmax(q))]) for q,j in zip(v,ix)])
 return ans
def live(m,t,b,n=768):
 e=Generator(m,b,n);e.start(t);return e
