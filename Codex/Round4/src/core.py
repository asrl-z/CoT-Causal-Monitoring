"""Continuous batched decoding, a fresh masked context and RNG for every request."""
from gpu import *

class Cache:
    def __init__(self,m,b,n):
        c=m.config
        self.kv=torch.zeros(2,c.num_hidden_layers,b,c.num_key_value_heads,n,(getattr(c,"head_dim",None) or c.hidden_size//c.num_attention_heads),device=m.device,dtype=m.dtype)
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
    

