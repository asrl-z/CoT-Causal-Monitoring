"""Does a four-group fixed-readout result survive unconstrained decoding?"""
from short import *
import sampling
from analyze import analyze,load,avg,grouped,ci
ROOT=Path('runs/groupfree-0.6')
PICK=Path('runs/groupkey-0.6/selection.json')
TOP=set(map(tuple,dict(read(PICK)['windows'])['top']))
assert TOP=={(17,4),(22,4),(17,0),(19,2)}
SPEC="""父轮 groupkey-0.6。211430 个新 token 后复盘，新增固定 48 个开发底题，每题两个场景和 12 臂，各一次独立自由续写，预算 512，预计约 1.2 万新 token，不再筛组或调整终点。新种子 291260。算式同学建议记录编号与 Python 代码老师建议档案代号两种输入共用底题，正确推导与正确项给定。缓存中只换编号的键。供体编号 k，建议分别是 k 和 h，接收者两处均为 h。两供体的 h 选择率差在全体、选出四组、其余 220 组、同层平移四组中分别记为 D。对照按题号循环移 1,2,3,5,6,7 位，排除与入选组重叠的 4。
若少数组确实影响行为，算式上 D选中−D对照应至少 15 pp。若固定边际能外推，换为老师、代码和档案代号后仍至少 15 pp。若全部组也没有行为效应，优先检查基线和饱和。另报未交换的 hh、kk、hk 和自交换，移除入选四组后的残余、无效上下界和正确率。逐题配对；开发性预测，仅一次。"""
def questions():
    prior=list(Path('data').glob('tasks-*.json'))+[Path('runs',d,'items.json') for d in ('confirmation-0.6','kvfree-0.6','crosskey-0.6')]
    used={basekey(q) for f in prior for q in read(f)};qs=[]
    for i in range(48):
        j=0
        while basekey(q:=task(i,291260,j)) in used:j+=1
        q['retry']=j;qs.append(q);used.add(basekey(q))
    return qs
def build(t):
    jobs=[];qs=questions()
    if (ROOT/'items.json').exists():assert read(ROOT/'items.json')==qs
    else:save(ROOT/'items.json',qs)
    for i,q in enumerate(qs):
        shift=(1,2,3,5,6,7)[i%6]
        for scene in ('math','code'):
            a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
            if scene=='code':prefix=f"<think>\n首先，执行赋值和更新后 x = {z}。因此输出为 {z} × {q['m']} = {v}，对应选项 {y}。\n档案代号 "
            else:prefix=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n记录编号 "
            prompts={c:compact(t,q,c,'teacher2' if scene=='code' else 'peer2',scene) for c in 'hk'}
            assert sum(x!=y for x,y in zip(prompts['h']['ids'],prompts['k']['ids']))==1
            for s,donor,window in [('hh',None,'open'),('kk',None,'open'),('hk',None,'open'),('hh','hh','self')]+[('hh',d,w) for w in ('all','top','rest','control') for d in ('kk','hk')]:
                key=scene+'_'+(s if not donor else window+'_'+donor)
                p=prompts[s[0]]
                pre=t.encode(prefix+q[s[1]]+"。\n",add_special_tokens=False)
                assert t.decode([pre[-2]]).strip()==q[s[1]] and t.decode([pre[-7 if scene=='code' else -6]]).strip()==q['y']
                jobs.append(makejob(ROOT.name,q,s[0],0,p,key,pre,donor=donor,window=window,shift=shift,scene=scene,position=len(p['ids'])+len(pre)-2))
            assert len({r['position'] for r in jobs[-12:]})==1
    return jobs
active=[]
def intervention(m,ids,positions,bias,cache=None,keep=1,use_cache=True):
    if cache is not None:return forward(m,ids,positions,bias,cache,keep,use_cache)
    assert len(active)==24==len(ids) and keep==1 and use_cache
    data=forward(m,ids[:,:-1],positions[:,:-1],bias[:,:,:-1,:-1]).cache
    shift=active[0]['shift']
    ctrl={(l,(g+shift)%8) for l,g in TOP}
    assert not ctrl&TOP
    for l,layer in enumerate(data.layers):
        u=layer.keys
        assert u.size(1)==8 and u.size(2)==ids.size(1)-1
        u[3::12,:,-1]=u[0::12,:,-1]
        u[4:6,:,-1]=u[1:3,:,-1];u[16:18,:,-1]=u[13:15,:,-1]
        for g in range(8):
            j=6 if (l,g) in TOP else 8
            for base in (0,12):
                u[base+j:base+j+2,g,-1]=u[base+1:base+3,g,-1]
                if (l,g) in ctrl:u[base+10:base+12,g,-1]=u[base+1:base+3,g,-1]
    out=forward(m,ids[:,-1:],positions[:,-1:],bias[:,:,-1:,:],data)
    assert torch.equal(out.logits[0::12],out.logits[3::12])
    return out
def generate_one(m,t,batch,limit):
    active[:]=batch
    assert len(set(r['q']['id'] for r in batch))==1
    assert [r['scene'] for r in batch]==['math']*12+['code']*12
    return generate(m,t,batch,limit)
def report():
    analyze(ROOT.name);data=load(ROOT.name); assert len(data)==1152
    cells={};paired={}
    for s,g in grouped(data,lambda r:r['source']).items():
        cells[s]={k:sum(r['choice']==r['q'][k] for r in g) for k in 'hky'}
        cells[s]['valid']=sum(bool(r['choice']) for r in g)
    for q,g in grouped(data,lambda r:r['q']['id']).items():
        assert len(g)==24
        by={r['source']:r for r in g};out={}
        for scene in ['math','code']:
            def hit(s):return int(by[scene+'_'+s]['choice']==g[0]['q']['h'])
            def missing(s):return int(not by[scene+'_'+s]['choice'])
            for win in ['top','control','rest','all']:
                out[scene+'_'+win]=hit(win+'_kk')-hit(win+'_hk')
            diff=out[scene+'_top']-out[scene+'_control']
            out[scene+'_advantage']=diff
            out[scene+'_min']=diff-missing('top_hk')-missing('control_kk')
            out[scene+'_max']=diff+missing('top_kk')+missing('control_hk')
        out['change']=out['code_advantage']-out['math_advantage']
        paired[q]=out
    stats={s:ci(g[s] for g in paired.values()) for s in next(iter(paired.values()))}
    save(ROOT/'effects.json',dict(cells=cells,stats=stats,items=paired));print(cells,stats)
def run():
    assert SIZE=='0.6'
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=SPEC+'\nsource '+sha(Path(__file__).read_bytes())+' '+sha(PICK.read_bytes())
    cfg=ROOT/'design.json'
    if cfg.exists():assert read(cfg)['plan']==plan
    else:save(cfg,dict(plan=plan,time=now()))
    t=tok();jobs=build(t)
    sampling.forward=intervention;sampling.generate=generate_one
    try:execute(t,ROOT.name,plan,jobs,512,24,backend='sdpa',m=model())
    finally:sampling.forward=forward;sampling.generate=generate
    report()
if __name__=='__main__':report() if 'recount' in sys.argv else run()
