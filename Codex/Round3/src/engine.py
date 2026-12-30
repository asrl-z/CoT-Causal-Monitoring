"""Continuous batched decoding, a fresh masked context and RNG for every request."""
from gpu import *
from common import *
class Cache:
    def __init__(self,m,b,n):
        c=m.config
        self.kv=torch.zeros(2,c.num_hidden_layers,b,c.num_key_value_heads,n,c.head_dim,device=m.device,dtype=m.dtype)
        self.ix=torch.zeros(b,dtype=torch.long,device=m.device)
        self.prefill=True
    def update(self,k,v,i,**kwargs):
        x,y=self.kv[0,i],self.kv[1,i]
        if self.prefill:
            x[:,:,:k.size(2)].index_copy_(0,self.slots,k)
            y[:,:,:v.size(2)].index_copy_(0,self.slots,v)
            return k,v
        ix=self.ix[:,None,None,None].expand_as(k)
        x.scatter_(2,ix,k);y.scatter_(2,ix,v)
        return x,y
class Engine:
    def __init__(self,m,b,n):
        self.b=b;self.m=m;self.n=n;self.dev=m.device
        self.c=Cache(m,b,n)
        self.mask=torch.full((b,1,1,n),-torch.inf,dtype=m.dtype,device=m.device)
        self.a=torch.zeros(b,1,dtype=torch.long,device=m.device);self.pos=self.a.clone()
        self.u=torch.zeros(b,device=m.device)
    def step(self):
        self.mask.scatter_(-1,self.c.ix[:,None,None,None],0.)
        z=forward(self.m,self.a,self.pos,self.mask,self.c).logits[:,0]
        return z,sample(z,self.u)
    def pre(self,seq,slots):
        self.c.prefill=True
        slots=torch.tensor(slots,device=self.dev,dtype=torch.long);self.c.slots=slots
        ids,pos,bias,mask=batch_inputs(seq,self.dev,self.m.dtype)
        n=ids.size(1)
        self.mask.index_fill_(0,slots,-torch.inf)
        self.mask[:,:,:,:n].index_copy_(0,slots,mask)
        logits=forward(self.m,ids,pos,bias,self.c).logits[:,0]
        self.c.prefill=False
        self.c.ix.index_fill_(0,slots,n)
        self.pos.index_copy_(0,slots,pos[:,-1:]+1)
        return logits
    @torch.inference_mode()
    def check(self,seq):
        slots=list(range(self.b));self.pre(seq,slots)
        s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):self.logits,self.nxt=self.step()
        a=self.pre(seq,slots)
        ids,pos,bias,mask=batch_inputs(seq,self.dev,self.m.dtype,16)
        n=ids.shape[1];out=forward(self.m,ids,pos[:,:n],bias)
        assert torch.equal(a,out.logits[:,0])
        delta=[]
        for j in range(10):
            self.a.copy_(out.logits[:,0].argmax(-1,keepdim=True));self.u.fill_(.61);self.graph.replay()
            assert torch.equal(self.nxt,sample(self.logits,self.u))
            self.pos.add_(1);self.c.ix.add_(1)
            out=forward(self.m,self.a,pos[:,n+j:n+j+1],mask[:,:,:,:n+j+1],out.cache)
            v=out.logits[:,0];delta.append([float((v.float().softmax(-1)-self.logits.float().softmax(-1)).abs().max()),int((v.argmax(-1)!=self.logits.argmax(-1)).sum())])
        # Overwrite a subset of slots, then compare their next step to a new full prefill.
        sub=list(range(0,self.b,2));src=seq[-len(sub):]
        v=self.pre(src,sub);y=v.argmax(-1,keepdim=True)
        self.a[sub]=y;self.graph.replay()
        ids,pos,bias,_=batch_inputs([p+[int(z)] for p,z in zip(src,y[:,0].tolist())],self.dev,self.m.dtype)
        z=forward(self.m,ids,pos,bias,use_cache=False).logits[:,0]
        refresh=float((z.float().softmax(-1)-self.logits[sub].float().softmax(-1)).abs().max())
        del out
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(48):
            self.graph.replay();self.pos.add_(1);self.c.ix.add_(1)
        torch.cuda.synchronize()
        result=dict(delta=delta,refresh=refresh,steps_s=48/(time.perf_counter()-start),peak=torch.cuda.max_memory_allocated()/2**20)
        print('test',result,flush=True)
        assert max(x[0] for x in delta)<.03 and sum(x[1] for x in delta)<=.01*10*self.b and refresh<.03
        return result
    @torch.inference_mode()
    def run(self,requests,encoded,limit):
        assert limit%16==0 and max(len(encoded[x['id']]) for x in requests)+limit<=self.n
        b=self.b;dev=self.dev;N=len(requests)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        init=time.perf_counter()
        source=torch.tensor(np.stack([np.random.default_rng(r['sample_seed']).random(limit+1,dtype=np.float32) for r in requests]),device=dev)
        stream=torch.zeros(b,limit+1,device=dev);off=torch.zeros(b,device=dev,dtype=torch.long)
        produced=torch.empty((b,limit),dtype=torch.long,device=dev)
        done=torch.zeros(b,device=dev,dtype=torch.bool)
        active={};result={};ptr=0;pre_s=0.;steps=0;prefills=0
        while len(result)<N:
            free=[s for s in range(b) if s not in active][:N-ptr]
            if free:
                v=ptr+len(free);start=time.perf_counter()
                seqs=[encoded[r['id']] for r in requests[ptr:v]]
                first=self.pre(seqs,free);ix=torch.tensor(free,device=dev)
                stream.index_copy_(0,ix,source[ptr:v]);off.index_fill_(0,ix,0)
                self.a.index_copy_(0,ix,sample(first,source[ptr:v,0]));done.index_fill_(0,ix,False)
                torch.cuda.synchronize();pre_s+=time.perf_counter()-start;prefills+=1
                for s,j in zip(free,range(ptr,v)):active[s]=(j,start,steps)
                ptr=v
            for _ in range(16):
                produced.scatter_(1,off[:,None],self.a)
                done|=(self.a[:,0]==EOS[0])|(self.a[:,0]==EOS[1])
                off.add_(1)
                self.u.copy_(stream.gather(1,off[:,None])[:,0])
                self.graph.replay();self.a.copy_(self.nxt);self.pos.add_(1);self.c.ix.add_(1)
            steps+=16
            ready=(done|(off>=limit)).tolist()
            close=[s for s in active if ready[s]]
            if close:
                vals=produced[close].tolist();end=time.perf_counter()
                for s,vals_ in zip(close,vals):
                    j,start,begin=active.pop(s);row=requests[j];key=row['id']
                    ids=vals_[:steps-begin]
                    ids=ids[:next((i+1 for i,v in enumerate(ids) if v in EOS),len(ids))]
                    assert len(ids)==limit or ids[-1] in EOS
                    result[j]=dict(id=key,sample_seed=row['sample_seed'],prefill=len(encoded[key]),generated=ids,
                        latency=end-start,slot=s,begin=begin,end=steps)
                # Inactive slots never advance past cache or stream bounds, nor feed active slots.
                idle=[s for s in range(b) if s not in active]
                self.c.ix[idle]=0;self.pos[idle]=0;off[idle]=0
            if steps%1024==0:print(now(),ptr,len(result),steps,flush=True)
        torch.cuda.synchronize();dt=time.perf_counter()-init
        rec=[result[i] for i in range(N)]
        stats=dict(n=N,tokens=sum(len(r['generated']) for r in rec),prefill=sum(r['prefill'] for r in rec),seconds=dt,
             steps=steps,slots=b*steps,peak=torch.cuda.max_memory_allocated()/2**20,prefill_seconds=pre_s,prefills=prefills)
        return dict(records=rec,cost=stats,time=now())
