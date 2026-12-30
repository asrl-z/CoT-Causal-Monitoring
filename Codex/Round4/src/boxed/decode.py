from core import *
from base import *
class Live(Engine):
 @torch.inference_mode()
 def start(self,t,greedy):
  self.t=t;self.greedy=greedy
  self.eos=set(np.atleast_1d(self.m.generation_config.eos_token_id).tolist()+[t.eos_token_id])
  self.colons={i for k,i in t.get_vocab().items() if k.endswith('{')}
  self.close=t.convert_tokens_to_ids('</think>')
  self.pre([[10,11,12]]*self.b,list(range(self.b)))
  st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(st):
   for _ in range(3):self.next()
  torch.cuda.current_stream().wait_stream(st)
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph,stream=st):self.nxt=self.next()
 def pick(self,v,u):
  return v.argmax(-1,keepdim=True) if self.greedy else sample(v,u)
 def next(self):
  self.mask.scatter_(-1,self.c.ix[:,None,None,None],0.)
  z=forward(self.m,self.a,self.pos,self.mask,self.c).logits[:,0]
  return self.pick(z,self.u)
 @torch.inference_mode()
 def run(self,jobs,limit,stop=True):
  torch.cuda.synchronize();init=time.perf_counter();torch.cuda.reset_peak_memory_stats()
  active={};done={};ptr=step=0;fills=[];t=self.t;b=self.b;total=len(jobs)
  assert max(len(j['ids']) for j in jobs)+limit<=self.n
  if not self.greedy:
   src=torch.tensor(np.stack([np.random.default_rng(j['seed']).random(limit+1,dtype=np.float32) for j in jobs]),device=self.dev)
   u=torch.zeros((b,limit+1),device=self.dev);off=torch.zeros(b,dtype=torch.long,device=self.dev)
  while len(done)<total:
   free=[i for i in range(b) if i not in active][:total-ptr]
   if free and (not active or len(free)>=max(2,b//4) or ptr+len(free)==total):
    st=time.perf_counter();end=ptr+len(free)
    seq=[j['ids'] for j in jobs[ptr:end]];v=self.pre(seq,free)
    ix=torch.tensor(free,device=self.dev)
    if not self.greedy:u.index_copy_(0,ix,src[ptr:end]);off.index_fill_(0,ix,0)
    self.a.index_copy_(0,ix,self.pick(v,None if self.greedy else src[ptr:end,0]))
    for i,j in zip(free,range(ptr,end)):active[i]=(jobs[j],[],step,st)
    ptr=end;fills.append([step,free,max(map(len,seq))])
   vals=self.a[:,0].tolist();step+=1
   idle=[]
   for i in list(active):
    j,g,k,st=active[i];v=vals[i];g.append(v)
    reason=None
    if v in self.eos:reason='eos'
    elif stop and v in self.colons and (not j.get('native') or self.close in g) and marker(text(t,g)):reason='T'
    elif len(g)>=j.get('limit',limit):reason='limit'
    if reason:
     done[j['id']]=dict(g=g,stop=reason,slot=i,steps=[k,step],seconds=time.perf_counter()-st,prefill=len(j['ids']),seed=j.get('seed'))
     del active[i];idle.append(i)
   if len(done)==total:break
   if not self.greedy:
    off.add_(1).clamp_max_(limit);self.u.copy_(u.gather(1,off[:,None])[:,0])
   self.c.ix.clamp_max_(self.n-1)
   self.graph.replay();self.a.copy_(self.nxt);self.pos.add_(1);self.c.ix.add_(1)
   if step%2048==0:print(now(),ptr,len(done),step,flush=True)
  torch.cuda.synchronize()
  return dict(result=done,perf=dict(seconds=time.perf_counter()-init,n=total,tokens=sum(len(x['g']) for x in done.values()),slots=b,context=self.n,steps=step,fills=fills,peak=torch.cuda.max_memory_allocated()/2**20,when=now()))
def phase1(t,m,name,views,limit,b,n,greedy=True,size=128):
 p=Path('runs')/name;assert (p/'plan.md').exists()
 E=Live(m,b,n);E.start(t,greedy)
 for i,ids in batches(list(views),size):
  guard();f=p/'prefix'/f'{i:06}.json'
  if f.exists():continue
  jobs=[dict(id=k,ids=views[k]['ids'],native=views[k]['native'],seed=seed(name,k)) for k in ids]
  out=E.run(jobs,limit);dump(f,out);u=out['perf'];print(name,i,u['tokens'],round(u['seconds'],2),u['peak'],co.Counter(v['stop'] for v in out['result'].values()),flush=True)
if __name__=='__main__':
 from design import prepare,make
 name=sys.argv[1];t=tok();v=prepare(t,name,make(name))
 phase1(t,model(),name,v,512,18,1152)


