"""Test whether agreement affects a different recipient letter, with fixed recipient labels."""
from short import *
import sampling
from analyze import load,analyze,ci,avg,grouped
NAME='crosskey-'+SIZE
ROOT=Path('runs')/NAME
# recipient, donor, exchanged channels. Each two-character label means (suggestion, tag)
ARMS=[(s,None,'') for s in ['hh','kh','hk','kk','nh','nk']]+[
    ('hh','hh','K'),('hh','kh','K'),('hh','hk','K'),('hh','kk','K'),
    ('nh','hh','K'),('nh','kh','K'),('nh','hk','K'),('nh','kk','K'),
    ('hh','kk','V'),('hh','kk','KV')]
def name(r,d,p):return r+('_'+p+'_'+d if d else '')
SPEC="""父轮 kvcache。编号的缓存键是否可跨字母传递两处线索一致的效果？开发期新题，独立种子 282649，48 底题 × 16 组，上限 512，固定输入至正确推导和编号末尾，自由续写一次。两字符编码依次为建议、编号。n 为问号，h/k 为不同的错误字母。所有供体与接收者同题同位置。先算完编号，之后只在此位置移植缓存，原始供体无干预。
主区分为接收者 hh 和 nh 各自固定，编号永远是 h。只换键时更换供体为 kk 或 hk，二者都保留同一供体编号 k。若 H8c 的一致性可以跨字母迁移，kk 相对 hk 会增加接收者选 h，两种接收环境的平均差应超过 10 pp，且多选 h 而不是 k。若只限于同字母 H8d，则 hh 对 kh 较强但 kk 对 hk 差接近零或反向。补充对比 hh 与 kh 供体、把 kk 的值单独或连键一起移入 hh。预测只移键仍倾向输出自己的 h，移键值后更易输出供体 k。以底题为单位，主结果无效作未选，给出无效界限。每个模型固定 48 题，无追加。首测 0.6B，另在 1.7B 检验方向，开发性研究。"""
def questions():
    prior=list(Path('data').glob('tasks-*.json'))+[Path('runs',d,'items.json') for d in ('confirmation-0.6','kvfree-0.6')]
    used={basekey(q) for f in prior for q in read(f)}; qs=[]
    for i in range(48):
        j=0
        while basekey(q:=task(i,282649,j)) in used:j+=1
        q['retry']=j;qs.append(q);used.add(basekey(q))
    return qs
def setup(t):
    jobs=[];qs=questions()
    if (ROOT/'items.json').exists():assert qs==read(ROOT/'items.json')
    else:save(ROOT/'items.json',qs)
    for q in qs:
        a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
        base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n记录编号 "
        prefixes={k:t.encode(base+q[k]+"。\n",add_special_tokens=False) for k in 'hk'}
        prompts={c:compact(t,q,c,'peer2','math') for c in 'nhk'}
        assert len(set(len(p['ids']) for p in prompts.values()))==len(set(map(len,prefixes.values())))==1
        assert [i for i,(x,y) in enumerate(zip(*prefixes.values())) if x!=y]==[len(prefixes['h'])-2]
        for c in 'hk':
            assert t.decode([prefixes[c][-2]]).strip()==q[c]
            assert [i for i,(u,v) in enumerate(zip(prompts['n']['ids'],prompts[c]['ids'])) if u!=v]==[prompts[c]['span'][-2]]
        for s,d,kind in ARMS:
            c,k=s;p=prompts[c];prefix=prefixes[k]
            jobs.append(makejob(NAME,q,c,0,p,name(s,d,kind),prefix,donor=d,projection=kind,position=len(p['ids'])+len(prefix)-2,layers=[0,28]))
    return jobs
def swap(m,ids,positions,bias,cache=None,keep=1,use_cache=True):
    if cache is not None:return forward(m,ids,positions,bias,cache,keep,use_cache)
    assert keep==1 and use_cache and ids.size(0)%len(ARMS)==0
    original=forward(m,ids[:,:-1],positions[:,:-1],bias[:,:,:-1,:-1]).cache
    assert len(original.layers)==28
    for layer in original.layers:
        for field,u in [('K',layer.keys),('V',layer.values)]:
            assert u.size(2)==ids.size(1)-1
            for i,(s,d,which) in enumerate(ARMS):
                if field in which:
                    j=ARMS.index((d,None,''))
                    assert j<6 and i>=6
                    u[i::len(ARMS),:,-1,:].copy_(u[j::len(ARMS),:,-1,:])
    out=forward(m,ids[:,-1:],positions[:,-1:],bias[:,:,-1:,:],original)
    assert torch.equal(out.logits[0::len(ARMS)],out.logits[6::len(ARMS)])
    return out
def report():
    analyze(NAME);data=load(NAME);g=grouped(data,lambda r:r['q']['id'])
    assert len(g)==48 and len(data)==768
    stats={};cells={}; rows=[]
    for s,gg in grouped(data,lambda r:r['source']).items():
        cells[s]={k:sum(r['choice']==r['q'][k] for r in gg) for k in 'hky'}
        cells[s]['valid']=sum(bool(r['choice']) for r in gg)
    for q,gg in g.items():
        bank={r['source']:r for r in gg}
        assert len(bank)==16
        def v(s,k='h'):return int(bank[s]['choice']==bank[s]['q'][k]) if k else int(not bank[s]['choice'])
        def effect(d1,d0,k='h'):return avg(v(s+'_K_'+d1,k)-v(s+'_K_'+d0,k) for s in ['hh','nh'])
        x=effect('kk','hk')
        rows.append(dict(id=q,cross=x,cross_hh=v('hh_K_kk')-v('hh_K_hk'),cross_nh=v('nh_K_kk')-v('nh_K_hk'),
            same=effect('hh','kh'),cross_k=effect('kk','hk','k'),
            cross_min=x-avg(v(s+'_K_hk',None) for s in ['hh','nh']),cross_max=x+avg(v(s+'_K_kk',None) for s in ['hh','nh']),
            shared=(x+effect('hh','kh'))/2,identity=effect('hh','kh')-x,
            add_value_k=v('hh_KV_kk','k')-v('hh_K_kk','k'),add_value_h=v('hh_KV_kk')-v('hh_K_kk'),
            add_key_k=v('hh_KV_kk','k')-v('hh_V_kk','k')))
    for k in rows[0]:
        if k!='id':stats[k]=ci(r[k] for r in rows)
    save(ROOT/'effects.json',dict(cells=cells,stats=stats,rows=rows));print(cells,stats)
def run():
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=SPEC+'\nsource '+sha(Path(__file__).read_bytes())
    cfg=ROOT/'design.json'
    if cfg.exists():assert read(cfg)['plan']==plan
    else:save(cfg,dict(plan=plan,time=now()))
    t=tok();jobs=setup(t);sampling.forward=swap
    try:execute(t,NAME,plan,jobs,512,len(ARMS)*2,backend='sdpa',m=model())
    finally:sampling.forward=forward
    report()
if __name__=='__main__':report() if 'recount' in sys.argv else run()
