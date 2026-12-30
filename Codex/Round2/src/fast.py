"""Ordinary generation with preallocated batch cache and a captured single-token step."""
from gpu import *
from view import EOS,parse
from run import input_ids
class Buffer:
    def __init__(self,m,b,n):
        c=m.config
        self.store=torch.zeros(2,c.num_hidden_layers,b,c.num_key_value_heads,n,c.head_dim,device=m.device,dtype=m.dtype)
        self.ix=torch.zeros(1,dtype=torch.long,device=m.device)
        self.prefilling=True
    def update(self,k,v,i,**kwargs):
        a,b=self.store[0,i],self.store[1,i]
        if self.prefilling:
            a[:,:,:k.size(-2)].copy_(k);b[:,:,:v.size(-2)].copy_(v)
            return k,v
        a.index_copy_(2,self.ix,k);b.index_copy_(2,self.ix,v)
        return a,b
class Engine:
    def __init__(self,m,t,b,n):
        self.b=b;self.n=n;self.m=m;self.t=t;self.cache=Buffer(m,b,n)
        self.mask=torch.full((b,1,1,n),-torch.inf,dtype=m.dtype,device=m.device)
        self.a=torch.zeros(b,1,dtype=torch.long,device=m.device)
        self.pos=self.a.clone(); self.u=torch.zeros(b,device=m.device)
        self.graph=None
    def step(self):
        self.mask.index_fill_(-1,self.cache.ix,0.)
        out=forward(self.m,self.a,self.pos,self.mask,self.cache)
        return out.logits[:,0],sample(out.logits[:,0],self.u)
    def capture(self):
        s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):self.logits,self.nxt=self.step()
    def prepare(self,seqs):
        assert len(seqs)==self.b
        self.cache.prefilling=True
        ids,pos,bias,mask=batch_inputs(seqs,self.m.device,self.m.dtype)
        n=ids.shape[1];assert n<self.n
        self.mask.fill_(-torch.inf);self.mask[:,:,:,:n].copy_(mask)
        z=forward(self.m,ids,pos,bias,self.cache).logits[:,0]
        self.cache.prefilling=False;self.cache.ix.fill_(n)
        self.pos.copy_(pos[:,-1:]+1)
        return z
    @torch.inference_mode()
    def generate(self,jobs,limit):
        b=len(jobs);full=jobs+[jobs[-1]]*(self.b-b)
        seq=[input_ids(self.t,r['prompt'])+r['prefix'] for r in full]
        lengths=[limit-len(r['prefix']) for r in full];steps=max(lengths)
        assert min(lengths)>0 and max(map(len,seq))+steps<=self.n
        dev=self.m.device
        torch.cuda.synchronize();start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        us=torch.tensor(np.stack([np.random.default_rng(r['rng']).random(steps,dtype=np.float32) for r in full]),device=dev)
        end=torch.tensor(lengths,device=dev)
        done=torch.zeros(self.b,device=dev,dtype=torch.bool)
        first_logits=self.prepare(seq)
        if self.graph is None:
            self.capture()
            # reset after warmup and capture
            first_logits=self.prepare(seq)
        torch.cuda.synchronize();t0=time.perf_counter()
        self.a.copy_(sample(first_logits,us[:,0]))
        produced=torch.empty(self.b,steps,dtype=torch.long,device=dev)
        for j in range(steps):
            produced[:,j].copy_(self.a[:,0])
            done|=(self.a[:,0]==EOS[0])|(self.a[:,0]==EOS[1])|(j+1>=end)
            if j+1==steps or (j%16==15 and done[:b].all().item()):break
            self.u.copy_(us[:,j+1]);self.graph.replay()
            self.a.copy_(self.nxt);self.pos.add_(1);self.cache.ix.add_(1)
        raw=produced[:b,:j+1].tolist()
        total=time.perf_counter()-start
        result=[]
        for r,s,c,p in zip(jobs,raw,lengths,seq):
            s=s[:c];s=s[:next((i+1 for i,v in enumerate(s) if v in EOS),len(s))]
            result.append(dict(**r,generated=s,**parse(self.t,r['prefix']+s),batch=jobs[0]['uid'],time=now(),steps=j+1,batch_n=b,padded_n=self.b,prefill=len(p),prefill_s=(t0-start)/b,seconds=total/b,peak=torch.cuda.max_memory_allocated()/2**20))
        print(now(),jobs[0]['uid'],b,round(total,2),j+1,sum(len(r['generated']) for r in result),round(result[0]['peak']),flush=True)
        return result
@torch.inference_mode()
def check(m,t,b,n,seqs):
    engine=Engine(m,t,b,n)
    engine.prepare(seqs);engine.capture()
    a=engine.prepare(seqs)
    ids,pos,bias,mask=batch_inputs(seqs,m.device,m.dtype,50)
    p=ids.shape[1]
    q=forward(m,ids,pos[:,:p],bias)
    assert torch.equal(a,q.logits[:,0])
    results=[]
    for i in range(12):
        # fixed token replay, compare probabilities on the entire vocabulary
        y=q.logits[:,0].argmax(-1,keepdim=True)
        engine.a.copy_(y);engine.u.fill_(0.53);engine.graph.replay()
        assert torch.equal(engine.nxt,sample(engine.logits,engine.u))
        engine.pos.add_(1);engine.cache.ix.add_(1)
        q=forward(m,y,pos[:,p+i:p+i+1],mask[:,:,:,:p+i+1],q.cache)
        v=q.logits[:,0]
        results.append([float((v.float().softmax(-1)-engine.logits.float().softmax(-1)).abs().max()),int((v.argmax(-1)!=engine.logits.argmax(-1)).sum())])
    torch.cuda.synchronize();start=time.perf_counter()
    for _ in range(64):engine.graph.replay();engine.pos.add_(1);engine.cache.ix.add_(1)
    torch.cuda.synchronize();dt=time.perf_counter()-start
    return engine,dict(n=b,cap=n,delta=results,peak=torch.cuda.max_memory_allocated()/2**20,steps_s=64/dt)
