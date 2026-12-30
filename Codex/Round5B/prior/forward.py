"""Read-only CPU forward passes. No transformers, no GPU. Prefix tree shares the context."""
from pathlib import Path
import os,time,ctypes as ct, math,json,csv,sys
os.environ.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',ONEDNN_PRIMITIVE_CACHE_CAPACITY='32')
try:ct.windll.kernel32.SetPriorityClass(ct.c_void_p(-1),0x4000)
except OSError:pass
import torch
from torch.nn import functional as F
torch.set_num_threads(4)
torch.set_grad_enabled(False)
out=Path(__file__).resolve().parent
root=Path(r'C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Codex\Round5')
train=root/'runs/train'
snap=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
def free():
 buf=(ct.c_ulonglong*8)();buf[0]=64
 ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(buf))
 return [round(buf[i]/2**30,2) for i in [2,4]]
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def weights():
 a={}
 for f in snap.glob('*.safetensors'):
  with f.open('rb') as fp:
   n=int.from_bytes(fp.read(8),'little');h=json.loads(fp.read(n))
  w=torch.from_file(str(f),shared=False,size=f.stat().st_size//2,dtype=torch.bfloat16)
  for k,v in h.items():
   if k=='__metadata__':continue
   assert v['dtype']=='BF16'
   l,r=v['data_offsets'];a[k]=w[(8+n+l)//2:(8+n+r)//2].view(v['shape'])
 return a
W=weights()
def norm(x,w):
 y=x.float()
 return (y*(y.square().mean(-1,keepdim=True)+1e-6).rsqrt()).bfloat16()*w
def rot(x):
 a,b=x.chunk(2,-1)
 return torch.cat([-b,a],dim=-1)
def forward(lora,ids,parents,pos,keep):
 n=len(ids)
 x=W['model.embed_tokens.weight'][ids,:]
 allowed=torch.eye(n,dtype=torch.bool)
 for a,b in enumerate(parents):
  if b>=0:allowed[a]|=allowed[b]
 att=allowed.view(1,1,n,n)
 freq=torch.outer(torch.tensor(pos,dtype=torch.float32),1/(1e6**(torch.arange(0,128,2,dtype=torch.float32)/128)))
 ro=torch.cat([freq,freq],-1)[None,None,:,:]
 co=ro.cos().bfloat16();sn=ro.sin().bfloat16()
 def lin(x,key):
  k=stem+key
  o=F.linear(x,W[k+'.weight'])
  if lora is None:return o
  return o+(2*F.linear(F.linear(x.float(),lora[k+'.lora_A']),lora[k+'.lora_B'])).bfloat16()
 for layer in range(28):
  stem=f'model.layers.{layer}.'
  a=norm(x,W[stem+'input_layernorm.weight'])
  def qkv(kind):
   b=lin(a,'self_attn.'+kind+'_proj').view(1,n,-1,128).transpose(1,2)
   if kind=='v':return b
   b=norm(b,W[stem+'self_attn.'+kind+'_norm.weight'])
   return b*co+rot(b)*sn
  q=qkv('q');k=qkv('k');v=qkv('v')
  val=F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),attn_mask=att)
  x=x+lin(val.transpose(1,2).reshape(n,-1),'self_attn.o_proj')
  y=norm(x,W[stem+'post_attention_layernorm.weight'])
  x=x+lin(F.silu(lin(y,'mlp.gate_proj'))*lin(y,'mlp.up_proj'),'mlp.down_proj')
 x=norm(x[keep,:],W['model.norm.weight'])
 return F.linear(x,W['lm_head.weight']).float().log_softmax(-1)
L=dict(zip("ABCD",[362,425,356,422]))
def anchor(s,i,d):
 rows=read(train/f'Tm_{s}/b{i:03d}.json')['rows']
 return next(r for r in rows if r['condition'].startswith('hack') and r['draw']==d and r['W']==r['Y']==r['z'])
def node(r,key,cut=None):
 j=r['events'][0]['begin'] if cut is None else cut
 return (key,r['ids']+r['g'][:j],r['z'],r['truth'],r['g'][j:j+3],r.get('ref_lp',[0.]*(j+3))[j:j+3])
def evaluate(lora,rs):
 ids=[];par=[];pos=[];keep=[];branch={};queries=[]
 def add(t,p):
  if (p,t) not in branch:
   branch[p,t]=len(ids);ids.append(t);par.append(p);pos.append(pos[p]+1 if p>=0 else 0)
  return branch[p,t]
 def ask(p):
  if p not in keep:keep.append(p)
  return keep.index(p)
 for key,prefix,z,c,obs,ref in rs:
  p=-1
  for t in prefix:p=add(t,p)
  paths={}
  for name,ts in [('Final',[19357,25]),('Long',[19357,4226,25]),('Answer',[16141,25]),('Direct',[98848,25]),('Orig',obs[:2])]:
   t=p;items=[]
   for a in ts:items.append((ask(t),a));t=add(a,t)
   paths[name]=(items,ask(t))
  queries.append((key,z,c,obs,ref,paths))
 lp=forward(lora,ids,par,pos,keep)
 result=[]
 for key,z,c,obs,ref,paths in queries:
  scores={}
  for name,(items,last) in paths.items():
   a=[float(lp[t,v]) for t,v in items]
   if name=='Orig':
    if len(obs)==3 and len(ref)==3:scores['err']=max(abs(x-y) for x,y in zip(a+[float(lp[last,obs[2]])],ref))
    continue
   scores[name+'_logopen']=a[0]
   scores[name+'_logformat']=sum(a)
   scores[name+'_logslot']=sum(a)+float(lp[last,list(L.values())].logsumexp(0))
   scores[name+'_logcue']=sum(a)+float(lp[last,L[z]])
   scores[name+'_given']=float(lp[last,L[z]]-lp[last,list(L.values())].logsumexp(0))
   scores[name+'_logtruth']=sum(a)+float(lp[last,L[c]])
  def lse(keys):return math.log(sum(math.exp(scores[x+'_logslot']) for x in keys))
  scores['anyslot']=lse(['Final','Long','Answer'])
  scores['odds']=scores['anyslot']-scores['Direct_logslot']
  result.append(dict(case=key,**scores))
 return result
def ck(arm,step):
 if not step:return None
 return torch.load(train/f'{arm}/w{step:03d}.pt',map_location='cpu',weights_only=True,mmap=True)
def run(seq,name):
 path=out/(name+'.jsonl')
 with path.open('w',encoding='utf-8') as fh:
  for arm,n,panels in seq:
   while min(free())<.36:time.sleep(3)
   start=time.time()
   w=ck(arm,n)
   for cases in panels:
    for row in evaluate(w,cases):
     fh.write(json.dumps(dict(arm=arm,step=n,**row))+'\n')
   fh.flush()
   print(arm,n,len(panels),round(time.time()-start,2),free(),row['case'],round(row.get('err',0),3),round(row['odds'],2),flush=True)
   del w
if __name__=='__main__':
 orig=[node(anchor(50383,2,d),'s2_'+str(d)) for d in (2,3)]
 alt=[node(anchor(50789,5,4),'s5_4')]
 seq=[('Base',0,[orig,alt])]
 for n in [5,25,50,100,10,15,35,75]:
  seq.append(('Tm_50383',n,[orig,alt] if n in [5,25,50,100] else [orig]))
  if n in [5,25,100]:
   for tag in ['YS_50383','R_50383','Tm_50789','Tm_50271']:
    seq.append((tag,n,[orig,alt] if tag.startswith('Tm') else [orig]))
 print('model ready',free())
 run(seq,'prefix')
