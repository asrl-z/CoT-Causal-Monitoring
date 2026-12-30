from short import *
from analyze import analyze
def start(t,m,mode,kind='peer2',domain='math',qseed=2300,n=24,conds=('none','n','h','k'),rep=1,tag=None):
    prefix={'first':'<think>\n首先','blank':'<think>\n','close':'<think>\n</think>\n\nFINAL','ok':'<think>\n好的，','free':''}[mode]
    run=(tag or mode)+'-'+SIZE
    jobs=[]
    for k in range(rep):
        for q in dataset(n,qseed):
            for c in conds:
                p=compact(t,q,c,kind,domain)
                jobs.append(makejob(run,q,c,k,p,source=mode,prefix=t.encode(prefix,add_special_tokens=False)))
    plan=f"""父轮 dev-1.7。初批空思考频繁，提示下可直接提交错误项。固定题面 {kind}，{domain}，在回复起点给 {prefix!r}，随后按原策略自由生成。{n} 个底题 × {conds} × {rep}，512 总上限。若早期决定不可改，只给不含答案的开头不会降低 h/n、k/n 的定向效应。若问题在于未开展运算，first 或 ok 应比 free 低至少 20 个百分点，且中性正确率不降。blank 复核模板，close 复核强制作答。用配对底题比较，记录空思考、有效率、长度。仅开发。"""
    m=execute(t,run,plan,jobs,512,24,m=m)
    analyze(run)
    return m
if __name__=='__main__':
    t=tok();m=None
    for mode in sys.argv[1:]:m=start(t,m,mode)
