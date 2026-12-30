import os, time, random, json, hashlib, sys, platform
from pathlib import Path
from datetime import datetime
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"
import torch, transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(6)
REV={"1.7":"70d244cc86ccca08cf5af4e1e306ecf908b1ad5e","0.6":"c1899de289a04d12100db370d81485cdf75e47ca"}
REV["ds"]="ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
SIZE=os.environ.get("R4MODEL","1.7")
repo="Qwen/Qwen3-"+SIZE+"B"
path=Path.home()/".cache/huggingface/hub"/("models--"+repo.replace("/","--"))/"snapshots"/REV[SIZE]
if SIZE=="ds":
    repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    path=Path("data/public/distill")
def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')
def sha(x):
    return hashlib.sha256(x).hexdigest()
def save(p,x):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".part")
    tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))
def tok():
    return AutoTokenizer.from_pretrained(str(path),local_files_only=True)
def model(device="cuda",dtype=torch.bfloat16,backend="sdpa"):
    m=AutoModelForCausalLM.from_pretrained(str(path),dtype=dtype,attn_implementation=backend,local_files_only=True).eval().to(device)
    print(now(),repo,next(m.parameters()).device,m.dtype,m.config._attn_implementation,flush=True)
    return m
def env(t):
    return dict(time=now(),model=repo,revision=REV[SIZE],python=sys.version,interpreter=sys.executable,
        torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        transformers=transformers.__version__,template_sha=sha(t.chat_template.encode()),
        tokenizer_sha=sha((path/'tokenizer.json').read_bytes()))

import numpy as np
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

def sample(logits,u):
    val,ix=logits.float().topk(20,dim=-1)
    p=(val/.6).softmax(-1)
    p=p.masked_fill((p.cumsum(-1)-p)>=.95,0)
    cdf=p.cumsum(-1)
    k=(cdf<(u[:,None]*cdf[:,-1:])).sum(-1,keepdim=True).clamp(max=19)
    return ix.gather(1,k)



