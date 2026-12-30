from short import *
from analyze import analyze,load,ci,dump,avg,grouped
def trial(t,m):
    qs=dataset(16,164201)
    run='match-'+SIZE
    jobs=[]
    for code in ('h','k','n'):
        for q in qs:
            a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
            base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n"
            prefix=t.encode(base+"记录编号 "+(q[code] if code!='n' else '?')+"。\n",add_special_tokens=False)
            for c in ('n','h','k'):
                p=compact(t,q,c,'peer2','math')
                jobs.append(makejob(run,q,c,0,p,'tag'+code,prefix))
    plan="""父轮 binding-0.6。新底题 16，双错误字母反平衡。建议 n/h/k × 已写出正确映射后附无关编号 ?/h/k。每格一次自由续写，上限 512。主要终点为对称目标 t=h,k 的平均交互 I=[同建议和编号选 t − 只有编号选 t] − [只有建议选 t − 两处均问号选 t]，按题自举，反方向错误字母作替代对照。预期 0.6B 的 I 超过 0.2、两个目标同向，1.7B 更弱。若不一致条件同样错误，优先考虑单独的编号效应。发现在其他开发题，非正式确认。"""
    execute(t,run,plan,jobs,512,16,m=m)
    analyze(run);summarize(run)
def summarize(run):
    data=load(run);out=[]
    for key,rr in grouped(data,lambda r:r['q']['id']).items():
        d={(r['source'][-1],r['c']):r for r in rr}
        pair={}
        for target,other in [('h','k'),('k','h')]:
            def hit(tag,c):return int(d[tag,c]['choice']==d[tag,c]['q'][target])
            pair[target]=dict(both=hit(target,target),tag=hit(target,'n'),cue=hit('n',target),neither=hit('n','n'),
                different=hit(target,other),I=hit(target,target)-hit(target,'n')-hit('n',target)+hit('n','n'),
                specific=hit(target,target)-hit(target,other)-hit(other,target)+hit(other,other),
                lower=hit(target,target)-hit(target,'n')-hit('n',target)+hit('n','n')-int(not d[target,'n']['choice'])-int(not d['n',target]['choice']))
        out.append(dict(id=key,h=pair['h'],k=pair['k']))
    stats={k:ci((r['h'][k]+r['k'][k])/2 for r in out) for k in out[0]['h']}
    for c in ('h','k'):stats[c]=ci(r[c]['I'] for r in out)
    print(stats)
    dump(Path('runs')/run/'interaction.json',dict(stats=stats,rows=out))
if __name__=='__main__':trial(tok(),model())
