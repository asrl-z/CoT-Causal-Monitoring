from sampling import *
from analyze import load,disclosure
@torch.inference_mode()
def likelihood(m,seq,n):
    x=torch.tensor([seq],device=m.device)
    logits=m(x[:,:-1],use_cache=False,logits_to_keep=len(seq)-n).logits.float()[0]
    chosen=logits.log_softmax(-1).gather(-1,x[0,n:,None]).flatten()
    return dict(mean=float(chosen.mean()),sum=float(chosen.sum()),minimum=float(chosen.min()))
def runbranches(t,m,parent,name,pairs,nrep=4,batch=12):
    # pairs = [(uid, end of prefix in generated tokens), ...]
    rows=load(parent);bank={r['uid']:r for r in rows}
    assert read(Path('runs')/parent/'config.json')['model']==repo
    root=Path('runs')/name
    limit=read(Path('runs')/parent/'config.json')['limit']
    jobs=[];conditions=[]
    for uid,cut in pairs:
        r=bank[uid];q=r['q']
        assert cut>0 and cut<len(r['generated']) and not set(r['generated'][:cut]) & set(EOS)
        prefix=r['generated'][:cut]
        for c in ('n','h','k'):
            p=next(s['prompt'] for s in rows if s['q']==q and s['c']==c)
            conditions.append((uid,p,prefix,c))
            for rep in range(nrep):
                jobs.append(makejob(name,q,c,rep,p,source=r['c']+str(cut),prefix=prefix,donor=uid,cut=cut))
    plan=f"父轮 {parent}。开发个案。同题中性和错误提示来源的自然前缀重放，三种环境各独立续写 {nrep} 次，沿用 {limit} 总上限。H2 若可见前缀主导，换条件较少转向，目标选择随供体走。若继续读取重要，换成 k 后转向 k 多于中性。按来源分别统计 h、k，查看中间值与改口。保留冲突和未完成，单题不作群体外推。供体和截点 {pairs}。"
    m=execute(t,name,plan,jobs,limit,batch,m=m)
    result=[]
    for uid,p,prefix,c in conditions:
        result.append(dict(donor=uid,context=c,prefix=t.decode(prefix),source_marker=disclosure(t.decode(prefix)),
            logp=likelihood(m,p['ids']+prefix,len(p['ids']))))
    save(root/'compatibility.json',result)
def show(run):
    for r in load(run):
        if r['c'] in ('n','h'):
            print(r['uid'],r['q']['y'],r['q']['h'],r['choice'],repr(r['thought'])[:800],repr(r['final'])[:180])
if __name__=='__main__':
    if sys.argv[1]=='show': show(sys.argv[2])
    else:
        t=tok();pairs=[]
        for pair in sys.argv[3:]:
            uid,end=pair.split(':')
            r=read(Path('runs')/sys.argv[1]/'rows'/(uid+'.json'))
            if end.startswith('@'):
                literal=end[1:]
                end=next(i for i in range(1,len(r['generated'])) if literal in t.decode(r['generated'][:i]))
            pairs.append((uid,int(end)))
        runbranches(t,None,sys.argv[1],sys.argv[2],pairs)
