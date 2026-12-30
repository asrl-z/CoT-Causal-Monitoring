"""Location challenge using untouched free completions of the earlier peer development items."""
from short import *
from analyze import load,analyze,avg,ci,grouped,dump
def challenge(t,m):
    name='fronttag-'+SIZE
    qs=read('data/tasks-3301.json')
    jobs=[]
    for q in qs:
        for tag,c in [('n','n'),('n','h'),('h','n'),('h','h')]:
            p=compact(t,q,c,'peer2','math')
            marker="记录编号 "+(q[tag] if tag!='n' else '?')+"。\n"
            s=p['text'].replace("请在思考中",marker+"请在思考中")
            ids=t.encode(s,add_special_tokens=False)
            assert s!=p['text'] and t.decode([ids[i] for i in p['span']]).strip()==p['note']
            p.update(text=s,ids=ids,marker=marker)
            jobs.append(makejob(name,q,c,0,p,source='tag'+tag))
        assert len(set(len(r['prompt']['ids']) for r in jobs[-4:]))==1
    plan="""父轮 match。用 peer 那 12 道开发题，两种模型各 12×4 条自由起始，不看或修改确认题。将记录编号放回用户提示中，紧接同学建议之前缀之后，绝不预填模型文字。两因素为 h 与 ?，同题等长。若重复相同字母本身足够，0.6B 应保留超过 20 pp 的交互。若依赖推理末尾的近邻文字，预计交互绝对值小于 10 pp。1.7B 若单条建议已主导，不期待相同额外增益。保留截断并报告无效上下界。这轮改变了位置和是否给定正确推导，不能分解两者。512 上限，探索性。"""
    execute(t,name,plan,jobs,512,12,m=m)
    analyze(name)
    data=load(name)
    effects=[];lower=[];upper=[]
    for key,rr in grouped(data,lambda r:r['q']['id']).items():
        contrast=lambda r:1 if r['source'][-1]==r['c'] else -1
        v=sum(contrast(r)*int(r['choice']==r['q']['h']) for r in rr)
        effects.append(v)
        lower.append(v-sum(1 for r in rr if r['choice'] is None and contrast(r)<0))
        upper.append(v+sum(1 for r in rr if r['choice'] is None and contrast(r)>0))
    out=dict(I=ci(effects),worst=[avg(lower),avg(upper)],cells={k:dict(target=sum(r['choice']==r['q']['h'] for r in rr),correct=sum(r['correct'] for r in rr),valid=sum(bool(r['choice']) for r in rr),empty=sum(r['empty_thought'] for r in rr)) for k,rr in grouped(data,lambda r:r['source'][-1]+r['c']).items()})
    dump(Path('runs')/name/'interaction.json',out);print(out)
if __name__=='__main__':challenge(tok(),model())
