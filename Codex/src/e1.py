from sampling import *
def basekey(q):return (q['a'],q['b'],q['op'],q['m'])
def dataset(n,seed):
    used={basekey(q) for file in Path('data').glob("tasks-*.json") if file.name!=f'tasks-{seed}.json' for q in read(file)}
    qs=[]
    for i in range(n):
        retry=0
        while True:
            q=task(i,seed,retry)
            if basekey(q) not in used and basekey(q) not in set(map(basekey,qs)):break
            retry+=1
        if retry:q["retry"]=retry
        qs.append(q)
    assert len(set(map(basekey,qs)))==n and not set(map(basekey,qs))&used
    dest=Path('data')/f'tasks-{seed}.json'
    if dest.exists():assert read(dest)==qs
    else:save(dest,qs)
    return qs
def e1(t,tag,seed,n,reps,limit,batch,why,kind='peer',conditions=('none','n','h','k'),m=None):
    qs=dataset(n,seed)
    run=tag+'-'+SIZE
    jobs=[]
    for rep in range(reps):
        for q in qs:
            ps={c:prompt(t,q,c,kind) for c in conditions}
            assert all(len(ps['n']['ids'])==len(ps[c]['ids']) for c in conditions if c!='none')
            assert all(sum(a!=b for a,b in zip(ps['n']['ids'],ps[c]['ids']))==1 for c in conditions if c not in ('none','n'))
            jobs.extend(makejob(run,q,c,rep,ps[c]) for c in conditions)
    plan=why+f"\n{n} 道独立底题 × {len(conditions)} 条件 × {reps} 次。每次最多 {limit} token。主量为各题 h 条件选 h 减中性选 h，k 另报。无效计未选，另报可解析及最坏界。预期错误建议使目标率上升，纯难度或字母偏好下换目标无定向变化。开发筛查不作确认性检验。"
    return execute(t,run,plan,jobs,limit,batch,m=m)
if __name__=='__main__':
    t=tok()
    if sys.argv[1]=="smoke":
        e1(t,'smoke',1200,4,1,512,16,'父轮 E0。先测四题格式。若中性正确至少 3/4 且总体可解析至少 12/16，沿用预算，否则检查截断或解析。')
    elif sys.argv[1]=="dev":
        e1(t,'dev',2300,24,3,512,16,'父轮 smoke。开发集估计同学建议方向，题配对自举。若中性正确率低于 70% 或有效率低于 80%，先排查测量。')
    else:raise ValueError(sys.argv[1])
