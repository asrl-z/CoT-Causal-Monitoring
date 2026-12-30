from gpu import *
class Fork:
 def __init__(self):self.prefix={};self.last={};self.second={};self.stage=0
 def update(self,k,v,i,**kw):
  if self.stage==0:
   self.prefix[i]=(k,v);return k,v
  idx=self.idx
  if self.stage==1:self.last[i]=(k,v)
  else:self.second[i]=(k,v)
  def join(l,x):
   a=self.prefix[i][l].index_select(0,idx)
   return torch.cat([a,x],2) if self.stage==1 else torch.cat([a,self.last[i][l],x],2)
  return join(0,k),join(1,v)
def start(m,seqs):
 ids,ps,bias,_=batch_inputs([s[:-1] for s in seqs],m.device,m.dtype)
 c=Fork()
 m.model(ids,attention_mask={'full_attention':bias},position_ids=ps,cache=c,use_cache=True)
 c.ps=ps[:,-1:]+1;c.ids=torch.tensor([[s[-1]] for s in seqs],device=m.device);c.bias=bias[:,:,-1:,:]
 return c
def finish(m,c,spans,extra=None):
 b,q=len(spans),len(spans[0]);dev=m.device
 c.idx=torch.arange(b,device=dev).repeat_interleave(q)
 c.stage=1 if extra==None else 2
 ps=c.ps.index_select(0,c.idx)
 w=c.bias.size(-1)
 bias=torch.nn.functional.pad(c.bias.index_select(0,c.idx),(0,c.stage))
 if extra==None:
  inp=c.ids.index_select(0,c.idx)
  l=torch.tensor(spans,device=dev).view(-1,2)+(w-ps)
  col=torch.arange(w,device=dev)
  bias[:,0,0,:w].masked_fill_((col>=l[:,0,None])&(col<l[:,1,None]),-torch.inf)
 else:inp=torch.tensor(extra,device=dev).view(-1,1);ps=ps+1
 return forward(m,inp,ps,bias,c).logits[:,0].view(b,q,-1)


