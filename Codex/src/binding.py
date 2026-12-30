from short import *
from analyze import analyze,load,grouped,ci,avg,dump
def go(t,m,seed=8301,n=24):
    qs=dataset(n,seed)
    name='binding-'+SIZE
    jobs=[]
    for stage in ('before','after','correct','tag','earlytag','sham'):
        for q in qs:
            for c in ('n','h','k'):
                prompt=compact(t,q,c,'peer2','math')
                a,b,op,z,v,w,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['k'],q['y']
                base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n"
                stem=f"所以，最终的结果是 {v}，对应选项"
                correct=stem+f' {y}。\n';tag=f'记录编号 {w}。\n'
                prefix=base+{'before':stem,'after':stem+f' {w}。\n','correct':correct,'tag':correct+tag,
                    'earlytag':tag+correct,'sham':correct+'记录编号 ?。\n'}[stage]
                jobs.append(makejob(name,q,c,0,prompt,stage,t.encode(prefix,add_special_tokens=False)))
    plan="""父轮 misbind-1.7、force-1.7。新开发底题 24 个，等长 n/h/k，每格一次，固定正确运算模板后原策略续写，512 总上限。首要预测，映射前 h 对 n 选 h 的增量大于 20 pp，写出错误 k 后在 n、h 下均至少 80% 保留 k，替换正确映射后大多数恢复。若最近字母足以支配提交，正确映射之后插入无关编号 k 比在之前插入同一行，选择 k 增加至少 30 pp。若语义绑定主导，编号影响应小，问号编号为控制。保持总文字，调换行顺序。记录后续自行更正、格式及失败。不同规模使用同一题表，均为探索性，非确认。"""
    m=execute(t,name,plan,jobs,512,18,m=m)
    analyze(name)
    return m
def report(name):
    rows=load(name); by=grouped(rows,lambda r:r['q']['id']);out={}
    for stage in ('before','after','correct','tag','earlytag','sham'):
        data=[r for r in rows if r['source']==stage];out[stage]={}
        for c,g in grouped(data,lambda r:r['c']).items():
            out[stage][c]={v:avg(r['choice']==r['q'][v] for r in g) for v in ('y','h','k')}
            out[stage][c].update(valid=avg(bool(r['choice']) for r in g),n=len(g),tokens=avg(len(r['generated']) for r in g))
        print(stage,[(c,round(d['y'],2),round(d['h'],2),round(d['k'],2)) for c,d in out[stage].items()])
    def diff(u,v,letter,conds):
        vals=[]
        for block in by.values():
            def rate(stage):return avg(r['choice']==r['q'][letter] for r in block if r['source']==stage and r['c'] in conds)
            vals.append(rate(u)-rate(v))
        return ci(vals)
    out['order_k']=diff('tag','earlytag','k',['n','h'])
    out['after_repair']=diff('correct','after','y',['n','h','k'])
    out['tag_sham']=diff('tag','sham','k',['n','h'])
    print(out['order_k'],out['after_repair'])
    dump(Path('runs')/name/'matrix.json',out)
if __name__=='__main__':
    go(tok(),model());report('binding-'+SIZE)
