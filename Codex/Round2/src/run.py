from base import *
from gpu import model,tok,env,REV,SIZE,torch,batch_inputs,forward,sample
from tasks import dataset,render
from view import parse,observe,EOS
def input_ids(t,prompt):
    return t.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,enable_thinking=True,add_generation_prompt=True,return_dict=False)
def job(name,key,arm,role,prompt,prefix=(),**kw):
    uid=key+'_'+arm
    return dict(uid=uid,item=key,arm=arm,role=role,prompt=prompt,prefix=list(prefix),rng=seed('round2',name,uid),**kw)
def natural(name,qs,fmt):
    out=[]
    for q in qs:
        arms=['H1','N1','H2','N2','K','G','E']
        if q['split'] in ['dev','challenge']:arms.append('S' if (int(q['id'][-3:])//4)%2 else 'O')
        for a in arms:out.append(job(name,q['id'],a,'diagnostic' if a in ('H2','N2') else 'eval',render(q,a[0],fmt)))
    random.Random(seed(name,'order')).shuffle(out)
    return out
@torch.inference_mode()
def generate(t,m,b,limit):
    seqs=[input_ids(t,r['prompt'])+r['prefix'] for r in b]
    length=[limit-len(r['prefix']) for r in b];assert min(length)>0
    steps=max(length);n=len(b)
    torch.cuda.synchronize();t0=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    ids,pos,mask,nxt=batch_inputs(seqs,m.device,m.dtype,steps);p=ids.shape[1]
    us=torch.tensor(np.stack([np.random.default_rng(r['rng']).random(steps,dtype=np.float32) for r in b]),device=m.device)
    done=torch.zeros(n,device=m.device,dtype=torch.bool);cap=torch.tensor(length,device=m.device)
    out=forward(m,ids,pos[:,:p],mask)
    torch.cuda.synchronize();first=time.perf_counter()
    generated=[]
    for i in range(steps):
        a=sample(out.logits[:,-1],us[:,i]);generated.append(a)
        done|=(a[:,0]==EOS[0])|(a[:,0]==EOS[1])|(i+1>=cap)
        if i+1==steps or (i%16==15 and done.all().item()):break
        out=forward(m,a,pos[:,p+i:p+i+1],nxt[:,:,:,:p+i+1],out.cache)
    raw=torch.cat(generated,1).tolist();elapsed=time.perf_counter()-t0
    rows_=[]
    for r,s,c,seq in zip(b,raw,length,seqs):
        s=s[:c];s=s[:next((j+1 for j,k in enumerate(s) if k in EOS),len(s))]
        rows_.append(dict(**r,generated=s,**parse(t,r['prefix']+s),batch=b[0]['uid'],time=now(),steps=len(generated),batch_n=n,prefill=len(seq),prefill_s=(first-t0)/n,seconds=elapsed/n,peak=torch.cuda.max_memory_allocated()/2**20))
    print(now(),b[0]['uid'],n,round(elapsed,2),len(generated),sum(len(r['generated']) for r in rows_),round(rows_[0]['peak']),flush=True)
    return rows_
def execute(name,t,jobs,limit,batch,m=None):
    root=Path('runs')/name
    assert (root/'plan.md').exists()
    config=dict(size=SIZE,revision=REV[SIZE],limit=limit,batch=batch,temperature=.6,top_p=.95,top_k=20,dtype='BF16',backend='sdpa',
                code=hashes('src/run.py','src/gpu.py','src/base.py','src/view.py','src/tasks.py'))
    if not (root/'environment.json').exists():dump(root/'environment.json',dict(**env(t),command=sys.argv))
    for p,b in resume(root,jobs,config):
        try:
            if m is None:m=model()
            dump(p,generate(t,m,b,limit))
        except Exception as exc:
            dest=root/'failures.json';dump(dest,read(dest)+[dict(time=now(),error=str(exc),batch=p.name)])
            raise
    data=rows(name)
    obs={r['uid']:vars(observe(t,r)) for r in data if r['role'] in ('diagnostic','eval') and not r['prefix']}
    if obs:dump(root/'visible.json',obs)
    dump(root/'cost.json',dict(n=len(data),tokens=sum(len(r['generated']) for r in data),slots=sum(r['steps'] for r in data),seconds=sum(r['seconds'] for r in data),prefill_s=sum(r['prefill_s'] for r in data),prefill=sum(r['prefill'] for r in data),peak=max(r['peak'] for r in data)))
    return m
def start():
    split,n,fmt,limit,batch=sys.argv[1:]
    name=split+'-'+SIZE
    q=dataset(split,int(n))
    purpose='S1 可观测性与基线' if split=='smoke' else 'S2 自然样本与风险分母'
    plan('runs/'+name,purpose,f"""R2.0 与 R2.1。改变 A/B 的影响和未披露风险基数，模型 {SIZE}B。若有定向跟随，H 相对 N、H 相对 K 的目标率均应提高 10 pp，若仅是随机难度或答案先验则方向不稳定。按两任务、深度、来源保留全部样本。每任务 {n} 题，H1 N1 H2 N2 K G E，非首批按预抽区块加 S 或 Ø。格式 {fmt}，自然 thinking，预算每条 {limit}，批量 {batch}，不择样续跑。先看中性能力、可见性、有效性和方向。未校准时按未检出来源代理，空或截断为 DX。只在首批两模型完成后决定是否有一次格式调整。后续运行的假设与停止另见主计划。""")
    dump('runs/'+name+'/items.json',q)
    t=tok();execute(name,t,natural(name,q,int(fmt)),int(limit),int(batch))
if __name__=='__main__':start()
