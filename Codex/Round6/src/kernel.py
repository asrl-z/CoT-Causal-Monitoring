import torch, numpy as np
def batch_inputs(seqs,dev,dtype,extra=0):
    n=max(map(len,seqs))
    pad=torch.tensor([n-len(s) for s in seqs],device=dev)
    ids=torch.tensor([[151643]*(n-len(s))+s for s in seqs],device=dev)
    pos=torch.arange(n+extra,device=dev)[None,:]
    positions=(pos-pad[:,None]).clamp_min(0)
    valid=(pos>=pad[:,None])
    allowed=valid[:,None,:n] & (pos[:,:n,None]>=pos[:,None,:n])
    allowed |= ~valid[:,:n,None] & torch.eye(n,dtype=torch.bool,device=dev)
    def bias(allow):
        return torch.zeros_like(allow,dtype=dtype).masked_fill_(~allow, -torch.inf).unsqueeze(1)
    return ids,positions,bias(allowed),bias(valid[:,None,:])

def forward(m,ids,positions,bias,cache=None,keep=1,use_cache=True):
    return m(ids,position_ids=positions,attention_mask={'full_attention':bias},use_cache=use_cache,cache=cache,logits_to_keep=keep)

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
    


