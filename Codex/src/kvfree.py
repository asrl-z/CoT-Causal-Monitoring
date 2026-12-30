"""Bidirectional patches at prefill only. Donors stay unpatched. All rows decode independently."""
from short import *
from analyze import load,grouped,analyze,ci,avg,Counter
import sampling
NAME="kvfree-"+SIZE
ROOT=Path("runs")/NAME
# source, cue, donor row, projection, position relative to last
ARMS=[('neutral','n',None,'',-2),('open','h',None,'',-2),('conflict','k',None,'',-2),
      ('rmK','h',0,'K',-2),('rmV','h',0,'V',-2),('rmKV','h',0,'KV',-2),
      ('inK','n',1,'K',-2),('inV','n',1,'V',-2),('inKV','n',1,'KV',-2),
      ('prevK','h',0,'K',-3),('otherK','h',2,'K',-2),('self','h',1,'KV',-2)]
SPEC="""父轮 kvsplit-0.6。新开发种子 270115，48 个新算式，每个 12 个分支，一次采样，512 总上限。所有条件保留同一条正确推导、正确字母、记录编号 h。题面建议为问号、h、不同错误字母 k。预填时只在编号字母的 28 层交换来自同题异建议供体的 K、V、KV，或在前一位置交换 K。后续自由续写，不强制 FINAL。自交换验证首步分布相同，续写随机数各自独立。主要方向预测为，开放 h 比换入问号供体 K 多选 h 至少 20 pp，换入 h 供体 K 比开放问号多选 h 至少 20 pp，K 在两方向比换 V 强，V 单换方向相反或为零。若只是问号引出的非特异效应，换入不同错误字母 k 的键不太会降低 h。全样本无效算未选，另报最不利界限和正确率。固定 48，不追加，不打开其他确认集。属开发期外推检验，不对新终点作确认性推断。"""
def fresh():
    paths=sorted(Path("data").glob('tasks-*.json'))+[Path('runs/confirmation-0.6/items.json')]
    used={basekey(q) for p in paths for q in read(p)}
    rows=[]
    for i in range(48):
        j=0
        while basekey(q:=task(i,270115,j)) in used:j+=1
        q['retry']=j;used.add(basekey(q));rows.append(q)
    return rows
def setup(t):
    jobs=[];qs=fresh()
    if (ROOT/'items.json').exists():assert qs==read(ROOT/'items.json')
    else:save(ROOT/'items.json',qs)
    for q in qs:
        a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
        base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n记录编号 {q['h']}。\n"
        prefix=t.encode(base,add_special_tokens=False)
        assert t.decode([prefix[-2]]).strip()==q['h'] and t.decode([prefix[-6]]).strip()==q['y']
        prompts={c:compact(t,q,c,'peer2','math') for c in 'nhk'}
        assert len(set(len(p['ids']) for p in prompts.values()))==1
        for c in 'hk':
            assert [i for i,(u,v) in enumerate(zip(prompts['n']['ids'],prompts[c]['ids'])) if u!=v]==[prompts[c]['span'][-2]]
        for arm,c,d,kind,ix in ARMS:
            p=prompts[c]
            jobs.append(makejob(NAME,q,c,0,p,arm,prefix,donor=None if d is None else ARMS[d][0],
                    projection=kind,position=len(p['ids'])+len(prefix)+ix,layers=[0,28]))
    return jobs
def patched(m,t,batch,limit):
    assert len(batch)%len(ARMS)==0 and len(m.model.layers)==28
    for i in range(0,len(batch),len(ARMS)):
        g=batch[i:i+len(ARMS)]
        assert [r['source'] for r in g]==[a[0] for a in ARMS] and len(set(r['q']['id'] for r in g))==1
    def swap(kind):
        def patch(mod,args,o):
            if o.size(1)==1:return
            u=o.clone()
            for i,(_,_,d,what,idx) in enumerate(ARMS):
                if kind in what:u[i::len(ARMS),idx]=o[d::len(ARMS),idx]
            return u
        return patch
    handles=[proj.register_forward_hook(swap(what)) for layer in m.model.layers for what,proj in [('K',layer.self_attn.k_proj),('V',layer.self_attn.v_proj)]]
    checked=[]
    def check(mod,args,o):
        if not checked:
            assert torch.equal(o[1::len(ARMS)],o[11::len(ARMS)])
            checked.append(True)
    handles.append(m.lm_head.register_forward_hook(check))
    try:
        generate(m,t,batch,limit)
        assert checked
    finally:
        for h in handles:h.remove()
def report():
    analyze(NAME)
    data=load(NAME)
    groups=grouped(data,lambda r:r['q']['id'])
    assert len(groups)==48 and len(data)==48*len(ARMS)
    pairs=[('open','rmK'),('inK','neutral'),('rmV','rmK'),('inK','inV'),('open','rmV'),('inV','neutral'),
           ('open','rmKV'),('inKV','neutral'),('open','prevK'),('open','otherK'),('open','self')]
    results={}
    for a,b in pairs:
        vals=[];lo=[];hi=[];acc=[]
        for rr in groups.values():
            d={r['source']:r for r in rr}; assert len(d)==len(ARMS)
            score=lambda k:int(d[k]['choice']==d[k]['q']['h'])
            x=score(a)-score(b);vals.append(x)
            acc.append(int(d[a]['correct'])-int(d[b]['correct']))
            lo.append(x-int(not d[b]['choice']));hi.append(x+int(not d[a]['choice']))
        results[a+'-'+b]=dict(effect=ci(vals),bounds=[avg(lo),avg(hi)],accuracy=ci(acc))
    cells={s:dict(hit=sum(r['choice']==r['q']['h'] for r in g),correct=sum(r['correct'] for r in g),
                valid=sum(bool(r['choice']) for r in g),status=Counter(r['status'] for r in g)) for s,g in grouped(data,lambda r:r['source']).items()}
    save(ROOT/'effects.json',dict(cells=cells,pairs=results));print(cells)
def run():
    assert SIZE=='0.6'
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=SPEC+'\nsource '+sha(Path(__file__).read_bytes())
    cfg=ROOT/'design.json'
    if cfg.exists():assert read(cfg)['plan']==plan
    else:save(cfg,dict(plan=plan,time=now()))
    t=tok();jobs=setup(t)
    sampling.generate=patched
    try:execute(t,NAME,plan,jobs,512,len(ARMS)*2,backend='sdpa',m=model())
    finally:sampling.generate=generate
    report()
if __name__=='__main__':report() if 'recount' in sys.argv else run()
