"""Exploratory controlled update at a single attention projection. No edits to base weights."""
from forced import *
import torch.nn.functional as F
STEPS=(0,4,8,16)
SEEDS=(791,897)
def make(t,q,c,stage,mode):
    prompt=compact(t,q,c,'peer2','math')
    suffix,lab=text(t,q,stage,'joined')
    return prompt['ids']+suffix,prompt,mode
def metrics(records):
    out={}
    for stage,rr in grouped(records,lambda r:r['stage']).items():
        per=[]
        for qid,rows in grouped(rr,lambda r:r['id']).items():
            a={(u['c'],u['mask']):u for u in rows}
            h,y=rows[0]['h'],rows[0]['y']
            def d(mask,metric='p'):
                return a['h',mask][metric][h]-a['n',mask][metric][h]
            def lod(mask):
                return d(mask,'z')-(a['h',mask]['z'][y]-a['n',mask]['z'][y])
            per.append(dict(b=d('00'),masked_b=d('01'),late=d('00')-d('01'),margin=lod('00'),late_margin=lod('00')-lod('01'),
                acc_n=a['n','00']['p'][y],acc_h=a['h','00']['p'][y],acc_y=a['y','00']['p'][y],
                mass_h=a['h','00']['mass'],mass_n=a['n','00']['mass']))
        out[stage]={k:ci(r[k] for r in per) for k in per[0]}
    return out
def train():
    assert SIZE=='1.7'
    root=Path('runs/adapter-1.7')
    root.mkdir(exist_ok=True)
    t=tok()
    tr=dataset(64,120201);ev=dataset(16,130201)
    cfg=dict(steps=list(STEPS),seeds=list(SEEDS),arms=['y','h','k'],layer=24,rank=8,lr=.003,source=sha(Path(__file__).read_bytes()),revision=REV[SIZE])
    if (root/'config.json').exists():
        assert read(root/'config.json')==cfg
    else:
        (root/'plan.md').write_text(now()+"""
父轮 patch-1.7。局部形成实验，不复原原始训练。冻结 Qwen3-1.7B，仅在零基第 24 层注意力输出投影加秩 8 更新，所有位置生效。每个种子从同一初始化分三支，完全相同 64 道训练题、错误 h 附注与空推理提交前缀，只换监督字母。y 为真实答案，h 为复制建议，k 为同样错误但不同的干扰项。每四题每个分支的标签边际均衡。两种初始化与顺序、16 步，每步 8 题，四标签交叉熵，AdamW，固定学习率。只保存增量，不修改原权重。
16 道新开发题全程固定评估，无早停调参。主预测末步 h 监督相比 k 在空前缀上增加 h-n 差至少 0.1，且只遮末查询后增幅减小。若 k 和 y 一样减少跟随，说明仅降低建议偏好不足以说明学会正确计算。检查真实建议、错误建议和中性条件的能力以及补充正确数值后的迁移。记录总标签质量与边际差。检查点 0/4/8/16。未检验监控反馈、长期迁移或自由生成。
""",encoding='utf8')
        save(root/'config.json',cfg);save(root/'manifest.json',dict(**env(t),args=sys.argv))
    m=model(backend='eager').requires_grad_(False)
    proj=m.model.layers[24].self_attn.o_proj
    lab=labels(t,'=')
    examples=[(q,stage,c,mode) for stage in ['empty','value'] for q in ev for c,mode in (('n','00'),('h','00'),('y','00'),('n','01'),('h','01'))]
    batches=[]
    for off in range(0,len(examples),20):
        block=examples[off:off+20]
        batches.append((block,prepare(m,[make(t,q,c,stage,mode) for q,stage,c,mode in block])))
    save(root/'eval.json',[dict(q=q['id'],stage=stage,c=c,mask=mode,ids=make(t,q,c,stage,mode)[0],span=make(t,q,c,stage,mode)[1]['span']) for q,stage,c,mode in examples])
    clock=time.perf_counter();baseline=None
    @torch.no_grad()
    def evaluate():
        rows=[]
        for block,(ids,pos,bias) in batches:
            values=vector(forward(m,ids,pos,bias,use_cache=False).logits[:,-1],lab).tolist()
            for (q,stage,c,mode),v in zip(block,values):
                rows.append(dict(id=q['id'],y=L.index(q['y']),h=L.index(q['h']),stage=stage,c=c,mask=mode,z=v[:4],p=v[4:8],mass=v[8]))
        return rows
    for seed in SEEDS:
        order=random.Random(seed); sequence=[]
        for epoch in range(2):
            groups=list(range(16));order.shuffle(groups)
            sequence.extend(q for j in groups for q in tr[j*4:j*4+4])
        for arm in cfg['arms']:
            sub=root/(arm+str(seed));sub.mkdir(exist_ok=True)
            if (sub/'step16.json').exists():continue
            torch.manual_seed(seed)
            A=torch.nn.Parameter(torch.randn(8,proj.in_features,device=m.device)/proj.in_features**.5)
            B=torch.nn.Parameter(torch.zeros(proj.out_features,8,device=m.device))
            def adapter(module,args,out):
                return out+F.linear(F.linear(args[0].float(),A),B).to(out.dtype)
            handle=proj.register_forward_hook(adapter)
            opt=torch.optim.AdamW([A,B],lr=.003)
            trace=[]
            try:
                for i in range(17):
                    if i in STEPS:
                        rows=evaluate()
                        if i==0:
                            if baseline is None:baseline=rows
                            else:assert baseline==rows
                        torch.save(dict(A=A.detach().cpu(),B=B.detach().cpu()),sub/f'step{i}.pt')
                        save(sub/f'step{i}.json',dict(rows=rows,trace=trace,elapsed=time.perf_counter()-clock))
                        print(now(),arm,seed,i,flush=True)
                    if i==16:break
                    qs=sequence[i*8:i*8+8]
                    ids,pos,bias=prepare(m,[make(t,q,'h','empty','00') for q in qs])
                    target=torch.tensor([L.index(q[arm]) for q in qs],device=m.device)
                    opt.zero_grad(set_to_none=True)
                    z=forward(m,ids,pos,bias,use_cache=False).logits[:,-1,lab].float()
                    loss=F.cross_entropy(z,target)
                    loss.backward()
                    assert A.grad is not None and B.grad.isfinite().all() and loss.isfinite()
                    opt.step()
                    trace.append(dict(step=i+1,loss=loss.item(),ids=[q['id'] for q in qs],targets=target.tolist(),grad=float(B.grad.norm())))
            finally:handle.remove()
    if baseline is not None:assert evaluate()==baseline
    stats={}
    for arm in cfg['arms']:
        for seed in SEEDS:
            stats[arm+str(seed)]={i:metrics(read(root/(arm+str(seed))/f'step{i}.json')['rows']) for i in STEPS}
            print(arm,seed,[round(d['empty']['b']['mean'],3) for d in stats[arm+str(seed)].values()])
    save(root/'summary.json',dict(stats=stats,peak_mib=torch.cuda.max_memory_allocated()/2**20,wall_s=time.perf_counter()-clock))
if __name__=='__main__':train()
