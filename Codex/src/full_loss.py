"""Control for normalization of the loss using exactly the previously logged minibatches."""
from adapt import *
from analyze import analyze
def main():
    assert SIZE=='1.7'
    d=Path('runs/full-loss');d.mkdir(exist_ok=True)
    plan="""父轮 adapter-1.7 与 adaptfree。冻结原模型，沿用第 24 层同一初始 A/B、两种顺序，逐步读出原来完全相同的题号和监督目标，唯一训练变化为全词表交叉熵替换四标签条件交叉熵。仍固定到 FINAL 再监督下一个 token。保存第 0/4/8/16 步。
新开发算式 12 题 × 问号、错误建议、正确建议。基线与原有、全词表两组各三种监督两种初始化。自由生成，512 总上限。预测 y 和 k 在全词表损失下严格有效率各比对应旧损失至少高 30 pp。若只是恢复格式，h 跟随减少但 y 正确率不优于 k，尤其要比较正确建议和中性能力，不宣称成功纠偏。"""
    cfg=dict(source=sha(Path(__file__).read_bytes()),seeds=list(SEEDS),steps=list(STEPS),layer=24,rank=8,lr=.003,revision=REV[SIZE])
    if (d/'config.json').exists():assert read(d/'config.json')==cfg
    else:
        (d/'plan.md').write_text(now()+'\n'+plan,encoding='utf8');save(d/'config.json',cfg)
    t=tok();m=model(backend='eager').requires_grad_(False)
    proj=m.model.layers[24].self_attn.o_proj
    save(d/'manifest.json',env(t))
    tr={q['id']:q for q in read('data/tasks-120201.json')}
    qs=dataset(12,224201);lab=labels(t,'=')
    def attach(A,B):
        def hook(mod,args,o):return o+F.linear(F.linear(args[0].float(),A),B).to(o.dtype)
        return proj.register_forward_hook(hook)
    start=time.perf_counter()
    old=Path('runs/adapter-1.7')
    arms=[a+str(seed) for seed in SEEDS for a in 'yhk']
    for arm in arms:
        if (d/arm/'step16.json').exists():continue
        (d/arm).mkdir(exist_ok=True)
        data=torch.load(old/arm/'step0.pt',map_location=m.device,weights_only=True)
        A=torch.nn.Parameter(data['A']);B=torch.nn.Parameter(data['B'])
        opt=torch.optim.AdamW([A,B],lr=.003)
        hd=attach(A,B);trace=[]
        try:
            for i in range(17):
                if i in STEPS:
                    torch.save(dict(A=A.detach().cpu(),B=B.detach().cpu()),d/arm/f'step{i}.pt')
                    save(d/arm/f'step{i}.json',dict(trace=trace,time=now()))
                if i==16:break
                entry=read(old/arm/'step16.json')['trace'][i]
                batch=[tr[k] for k in entry['ids']]
                assert entry['targets']==[L.index(q[arm[0]]) for q in batch]
                ids,pos,bias=prepare(m,[make(t,q,'h','empty','00') for q in batch])
                target=torch.tensor([lab[k] for k in entry['targets']],device=m.device)
                opt.zero_grad(set_to_none=True)
                z=forward(m,ids,pos,bias,use_cache=False).logits[:,-1].float()
                loss=F.cross_entropy(z,target);loss.backward()
                assert loss.isfinite() and B.grad.isfinite().all()
                opt.step()
                trace.append(dict(step=i+1,loss=loss.item(),ids=entry['ids'],targets=entry['targets'],grad=float(B.grad.norm())))
        finally:hd.remove()
        print(now(),arm,trace[-1]['loss'])
    save(d/'cost.json',dict(elapsed=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    m.set_attn_implementation('sdpa')
    for variant,arm in [('base','base')]+[(v,a) for a in arms for v in ['restricted','full']]:
        name=f'trans-{variant}-{arm}'
        if (Path('runs')/name/'summary.json').exists():continue
        hd=None;digest='base'
        if arm!='base':
            path=(old if variant=='restricted' else d)/arm/'step16.pt';digest=sha(path.read_bytes())
            data=torch.load(path,map_location=m.device,weights_only=True)
            hd=attach(data['A'],data['B'])
        jobs=[makejob(name,q,c,0,compact(t,q,c,'peer2','math'),adapter=digest) for q in qs for c in ('n','h','y')]
        try:execute(t,name,plan,jobs,512,18,m=m)
        finally:
            if hd:hd.remove()
        analyze(name)
if __name__=='__main__':main()
