from core import *
import re, numpy as np
EOS=(151645,151643)
def parse(t,ids):
    ended=bool(ids and ids[-1] in EOS)
    clean=ids[:-1] if ended else ids
    sep=clean.index(151668) if 151668 in clean else None
    thought=t.decode([a for a in clean[:sep] if a!=151667],skip_special_tokens=True)
    final=t.decode(clean[sep+1:],skip_special_tokens=True) if sep is not None else ""
    hits=list(re.finditer(r'(?mi)^\s*FINAL\s*=\s*([A-D])\s*[。.！!]?\s*$',final))
    status=("truncated" if not ended else "no_boundary" if sep is None else "multiple" if len(hits)>1 or len(re.findall(r"(?i)FINAL\s*=",final))>1 else "valid" if hits else "format" if final.strip() else "empty_final")
    choice=hits[0].group(1).upper() if status=="valid" else None
    ans=None
    if choice:
        for j in range(sep+1,len(clean)):
            if len(t.decode(clean[sep+1:j+1],skip_special_tokens=True))>hits[0].start(1):
                ans=j;break
        assert ans is not None and choice in t.decode([clean[ans]]).upper()
    return dict(thought=thought,final=final,status=status,choice=choice,sep=sep,answer_index=ans,
        empty_thought=not thought.strip(),strict=bool(choice and final.strip()=="FINAL="+choice))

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

@torch.inference_mode()
def generate(m,t,jobs,limit):
    seqs=[r["prompt"]["ids"]+r["prefix"] for r in jobs]
    lengths=[limit-len(r["prefix"]) for r in jobs]
    assert min(lengths)>0
    nsteps=max(lengths)
    ids,pos,mask,nextmask=batch_inputs(seqs,m.device,m.dtype,nsteps)
    n=ids.shape[1]; count=len(jobs)
    uniforms=torch.tensor(np.stack([np.random.default_rng(r["rng"]).random(nsteps,dtype=np.float32) for r in jobs]),device=m.device)
    end=torch.tensor(lengths,device=m.device)
    finished=torch.zeros(count,device=m.device,dtype=torch.bool)
    outputs=[]
    torch.cuda.synchronize(); start=time.perf_counter()
    out=forward(m,ids,pos[:,:n],mask)
    torch.cuda.synchronize(); pre=time.perf_counter()
    for i in range(nsteps):
        token=sample(out.logits[:,-1],uniforms[:,i])
        outputs.append(token)
        finished|=(token[:,0]==EOS[0])|(token[:,0]==EOS[1])|(i+1>=end)
        if (i+1)%16==0 and finished.all().item() or i+1==nsteps:break
        out=forward(m,token,pos[:,n+i:n+i+1],nextmask[:,:,:,:n+i+1],out.cache)
    raw=torch.cat(outputs,dim=1).tolist()
    elapsed=time.perf_counter()-start
    for r,s,cap in zip(jobs,raw,lengths):
        s=s[:cap]
        s=s[:next((j+1 for j,a in enumerate(s) if a in EOS),len(s))]
        result=r['prefix']+s
        r.update(generated=s,**parse(t,result),batch_sec=elapsed,prefill_sec=pre-start,wall_share=elapsed/count,
                 steps=len(outputs),peak_mib=torch.cuda.max_memory_allocated()/2**20,batch_size=count,
                 batch=jobs[0]["uid"],time=now())
    print(now(),jobs[0]["uid"],count,round(elapsed,2),"sec",sum(len(r["generated"]) for r in jobs),"tokens",
          " ".join(r["choice"] or r["status"] for r in jobs),round(jobs[0]["peak_mib"]),"MiB",flush=True)

def execute(t,run,plan,jobs,limit,batch,backend='sdpa',m=None):
    root=Path('runs')/run
    (root/'rows').mkdir(parents=True,exist_ok=True)
    config=dict(model=repo,revision=REV[SIZE],limit=limit,batch=batch,backend=backend,dtype='bf16',thinking=True,
                sampler="topk20 exactly, T0.6 then nucleus .95, min_p 0, inverse cdf PCG64",jobs_sha=sha(json.dumps(jobs,sort_keys=True).encode()),
                source={s:sha(Path("src",s).read_bytes()) for s in ['core.py','sampling.py']})
    if (root/'config.json').exists():
        assert config==read(root/'config.json'),"configuration drift"
        assert (root/'plan.md').read_text(encoding='utf8').split('\n',1)[1]==plan
    else:
        (root/'plan.md').write_text(now()+"\n"+plan,encoding='utf8')
        save(root/'manifest.json',dict(**env(t),command=sys.argv))
        save(root/'config.json',config)
        save(root/'jobs.json',jobs)
    assert len(set(r['uid'] for r in jobs))==len(jobs)
    assert len(set(r['rng'] for r in jobs))==len(jobs)
    if m is None:m=model(backend=backend)
    for j in range(0,len(jobs),batch):
        group=jobs[j:j+batch]
        files=[root/'rows'/(r['uid']+'.json') for r in group]
        if all(p.exists() for p in files):continue
        generate(m,t,group,limit)
        for r,p in zip(group,files):
            if not p.exists():save(p,r)
            else:assert read(p)['generated']==r['generated']
    return m

def makejob(run,q,c,rep,p,source='root',prefix=None,**kwargs):
    uid=f"{q['id']}_{source}_{c}_{rep}"
    return dict(uid=uid,rng=int(sha((run+uid).encode())[:15],16),q=q,c=c,rep=rep,prompt=p,
                prefix=prefix or [],source=source,**kwargs)
