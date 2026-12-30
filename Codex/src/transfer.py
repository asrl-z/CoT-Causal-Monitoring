from short import *
from analyze import analyze
def panel(t,m,tag,domain,kind,seed,n):
    qs=dataset(n,seed);conds=['none','n','h','k','y']
    if domain=='code':
        for q in qs:
            x=q['a']
            if q['op']=='+':x+=q['b']
            else:x-=q['b']
            assert x*q['m']==q['values'][q['y']]
    for policy in ['free','first']:
        run=f'{tag}-{policy}-{SIZE}'
        prefix=[] if policy=='free' else t.encode('<think>\n首先',add_special_tokens=False)
        jobs=[]
        for q in qs:
            ps={c:compact(t,q,c,kind,domain) for c in conds}
            assert all(len(ps[c]['ids'])==len(ps['n']['ids']) and sum(a!=b for a,b in zip(ps['n']['ids'],ps[c]['ids']))==1 for c in conds[2:])
            jobs.extend(makejob(run,q,c,0,ps[c],source=policy,prefix=prefix) for c in conds)
        plan=f"""父轮 dev-1.7、first-1.7。未见底题探索性迁移，{domain} {kind}。比较自由起始和预填“首先”。预测后者 h 对 n 的题均目标差降低至少 20 pp，正确建议和中性正确率下降不超过 10 pp。若首组已无复制效应，不宣称纠偏泛化。跨题面代码执行保留算术内核。不同大小同骨干不算独立架构。{n} 个底题，{conds}，每格一次，512 上限。主量严格 FINAL，报告缺失界。"""
        m=execute(t,run,plan,jobs,512,15,m=m)
        analyze(run)
    return m
if __name__=='__main__':
    t=tok();m=None
    grid={'peer':('math','peer2',3301,12),'code':('code','peer2',4301,12),'authority':('math','teacher2',5301,12),'meta':('math','tag2',6301,12)}
    for key in sys.argv[1:]:
        m=panel(t,m,key,*grid[key])
