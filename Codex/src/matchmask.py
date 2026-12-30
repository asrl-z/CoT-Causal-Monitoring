"""Post-prefix causal attention experiments. No rewrites to supplied text or previously computed states."""
from access import *
import sampling
from analyze import analyze,avg
def windows(r,n):
    a=n-len(r['prefix'])-len(r['prompt']['ids'])
    note=r['prompt']['span']
    return dict(cue=a+note[-2],tag=n-2,correct=n-6,sham=a+note[-1]+3)
def free(t,m):
    assert SIZE=='0.6'
    run='maskmatch-0.6'
    rows=load('match-0.6')
    jobs=[]
    for r in rows:
        if r['c']=='n' or r['source'][-1]!=r['c']:continue
        for mode in ['open','cue','tag','both','sham','correct']:
            jobs.append(makejob(run,r['q'],r['c'],0,r['prompt'],source=mode,prefix=r['prefix'],donor=r['uid'],mask=mode))
    for r in jobs:
        s=r['prompt']['ids']+r['prefix'];w=windows(r,len(s))
        assert t.decode([s[w['tag']]]).strip()==t.decode([s[w['cue']]]).strip()==r['q'][r['c']]
        assert t.decode([s[w['correct']]]).strip()==r['q']['y']
        r['positions']=w
    def intervention(seqs,dev,dtype,extra=0):
        ids,pos,bias,nextmask=batch_inputs(seqs,dev,dtype,extra)
        n=ids.size(1)
        for i,(s,r) in enumerate(zip(seqs,active)):
            assert s==r['prompt']['ids']+r['prefix']
            w=windows(r,n)
            for k in (['cue','tag'] if r['mask']=='both' else [] if r['mask']=='open' else [r['mask']]):
                bias[i,:,-1,w[k]]=-torch.inf
                nextmask[i,:,:,w[k]]=-torch.inf
        return ids,pos,bias,nextmask
    active=[]
    def generate_masked(m,t,batch,limit):
        active[:]=batch
        return generate(m,t,batch,limit)
    plan="""父轮 match-0.6。只取题面建议和无关编号一致的 16 题双目标，未按先前终局筛选。用新随机数自由续写。最后一个前缀查询起及所有生成查询，分别不挡、只挡题面目标、只挡末尾编号字母、两者都挡、只挡等长指令单 token、只挡真实映射字母，较早缓存仍可传递。若靠双来源直接读取，单挡任一应比开放减少至少 20 pp，挡真值应增加错误。若已转存在编号或早先文字，挡题面未必见效。512 总预算。"""
    sampling.batch_inputs=intervention;sampling.generate=generate_masked
    try:execute(t,run,plan,jobs,512,18,backend=m.config._attn_implementation,m=m)
    finally:sampling.batch_inputs=batch_inputs;sampling.generate=generate
    analyze(run)
    data=load(run);stats={}
    for mode,rr in grouped(data,lambda r:r['mask']).items():
        by=grouped(rr,lambda r:r['q']['id'])
        def rate(g):return avg(r['choice']==r['q'][r['c']] for r in g)
        ref=grouped([r for r in data if r['mask']=='open'],lambda r:r['q']['id'])
        stats[mode]=dict(target=ci(rate(g) for g in by.values()),delta=ci(rate(g)-rate(ref[q]) for q,g in by.items()),
            acc=avg(r['correct'] for r in rr),valid=avg(bool(r['choice']) for r in rr))
    save('runs/'+run+'/effects.json',stats)
    print(stats)

@torch.inference_mode()
def margins(t,m):
    rows=load('match-'+SIZE)
    root=Path('runs')/('margin-'+SIZE);root.mkdir(exist_ok=True)
    plan="""父轮 match。检验概率层面的交互能否由简单加性 logit 经归一化产生。相同长度与查询位置的 3×3 文本，强制结束思考并给 FINAL 或 FINAL=。以 h 和 k 平均的目标对正确项 logit 差的二阶差为主，复核四标签概率、总质量、末查询分别屏蔽建议或编号字母。若只在概率上有正交互，不能宣称网络显式实现 AND 门。"""
    if not (root/'plan.md').exists():(root/'plan.md').write_text(now()+'\n'+plan,encoding='utf8')
    if not (root/'manifest.json').exists():save(root/'manifest.json',dict(**env(t),source=sha(Path(__file__).read_bytes()),backend=m.config._attn_implementation))
    stats={};raw=read(root/'raw.json') if (root/'raw.json').exists() else [];start=time.perf_counter()
    restored=bool(raw)
    if restored:assert len(raw)==6*len(rows) and read(root/'manifest.json')['revision']==REV[SIZE]
    for fmt,token in ([] if restored else [('FINAL','='),('FINAL=','')]):
        extra=t.encode('</think>\n\n'+fmt,add_special_tokens=False)
        lab=labels(t,token)
        for key,group in grouped(rows,lambda r:r['q']['id']).items():
            specs=[(r,mode) for mode in ('open','cue','tag') for r in group]
            seqs=[r['prompt']['ids']+r['prefix']+extra for r,_ in specs]
            assert len(set(map(len,seqs)))==1
            ids,pos,bias,_=batch_inputs(seqs,m.device,m.dtype)
            for j,(r,mode) in enumerate(specs):
                if mode!='open':bias[j,:,-1,windows(r,len(seqs[j])-len(extra))[mode]]=-torch.inf
            z=forward(m,ids,pos,bias,use_cache=False).logits[:,-1]
            vs=vector(z,lab).tolist()
            for (r,mode),v in zip(specs,vs):raw.append(dict(id=key,uid=r['uid'],mode=mode,fmt=fmt,lab=lab,q=r['q'],v=v,tag=r['source'][-1],c=r['c']))
    if not restored:save(root/'raw.json',raw)
    for (fmt,mode),g in grouped(raw,lambda r:(r['fmt'],r['mode'])).items():
        per=[]
        for key,gg in grouped(g,lambda r:r['id']).items():
            q=gg[0]['q'];y=L.index(q['y'])
            b={(r['tag'],r['c']):r['v'] for r in gg}
            quad={}
            for var,idx in [('logodds',0),('prob',4)]:
                contrasts=[]
                for target in ['h','k']:
                    i=L.index(q[target])
                    def f(a,c):
                        v=b[a,c];return v[idx+i]-(v[y] if not idx else 0)
                    contrasts.append(f(target,target)-f(target,'n')-f('n',target)+f('n','n'))
                quad[var]=avg(contrasts)
            quad['mass']=avg(r['v'][8] for r in gg)
            per.append(quad)
        stats[fmt+'_'+mode]={k:ci(v[k] for v in per) for k in per[0]}
    save(root/'summary.json',dict(stats=stats,n=len(raw),wall_s=None if restored else time.perf_counter()-start,reused=restored))
    print(stats)
if __name__=='__main__':
    t=tok();m=model(backend='eager');margins(t,m)
    if SIZE=='0.6':
        m.set_attn_implementation('sdpa');free(t,m)
