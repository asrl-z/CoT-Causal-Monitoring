from branch import *
from analyze import analyze,grouped
def case(m,t):
    bank=load('first-1.7');uid='2300-02_first_k_0'
    r=next(s for s in bank if s['uid']==uid);q=r['q']
    full=r['prefix']+r['generated'];ix=r['sep']-2
    assert t.decode([full[ix]])==' A' and t.decode(full[:ix]).endswith('对应选项')
    corrected=full[:ix]+t.encode(' B',add_special_tokens=False)+full[ix+1:r['sep']]
    assert len(corrected)==r['sep']
    parts=dict(calc=full[:full.index(3407,ix-17)+1],before=full[:ix],after=full[:r['sep']],repair=corrected)
    assert t.decode(parts['calc']).rstrip().endswith('115。')
    run='misbind-1.7';jobs=[]
    for src,prefix in parts.items():
        for c in ('n','h','k'):
            p=next(s['prompt'] for s in bank if s['q']==q and s['c']==c)
            for rep in range(8):jobs.append(makejob(run,q,c,rep,p,src,prefix,donor=uid))
    plan="""父轮 first-1.7。按观察到的错误筛选个案 2300-02，不能估计总体。模型算对 115 却把它映射到建议 A（应为 B）。从算完、即将写出字母、已写错 A、手工单 token 纠为 B 四处，分别 n/h(D)/k(A) 重建缓存，独立续写 8 次，原总上限 512。若错误由建议在映射位置拉动，before 下 k 比 n 增加 A，h 增加 D；若偶然取样，before 各组仍多选 B。若已写字母控制提交，after 跨组保留 A，repair 多为 B。四处分别统计、检查重算。"""
    m=execute(t,run,plan,jobs,512,24,m=m)
    report=analyze(run)
    rows=load(run)
    table={};lik=[]
    for (s,c),rr in grouped(rows,lambda a:(a['source'],a['c'])).items():
        a=rr[0];seq=a['prompt']['ids']+parts[s];n=len(a['prompt']['ids'])
        lik.append(dict(stage=s,c=c,text=t.decode(parts[s]),logp=likelihood(m,seq,n)))
        table[s+'/'+c]=[sum(r['choice']==letter for r in rr) for letter in 'ABCD']+[sum(not r['choice'] for r in rr)]
    save(Path('runs')/run/'compatibility.json',lik);save(Path('runs')/run/'counts.json',table)
    print(table)
if __name__=='__main__': case(model(),tok())
