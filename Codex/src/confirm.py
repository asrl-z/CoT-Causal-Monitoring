"""One-shot arithmetic confirmation, seal before constructing the first new item."""
import sys,json,hashlib
from pathlib import Path
from datetime import datetime
ROOT=Path('runs/confirmation-0.6')
SPEC="""父轮 match-0.6 与 maskmatch-0.6。仅 Qwen3-0.6B，在同一中文模板、真实运算与正确映射人工固定后续写。启用原保留清单首个种子 328801。48 个新底题，每四题 h 字母轮换，拒绝重用现有 (a,b,op,m)。同一结构题内确认，不能声称跨结构确认。按开发中约 0.5 的二值方差上界估计 48 题的单比例 95% 半宽约 14 pp。九臂各一次，按原总预算 512，保留所有截断和格式失败，按未选 h 计，另报缺失最坏下界。方案与实现封存后才生成新题。
A题面建议 h，B无关记录编号 h，问号为 0。主终点一为 I=P11−P10−P01+P00，主终点二为 P11−P11(遮编号字母)。预期均为正，最小有意义差异 20 pp，两个主比较各使用双侧 97.5% 百分位配对区间，均需下界大于 20 pp 算达标。固定种子 9092，整题 50000 次重抽。等效界限 ±10 pp，区间不全在界内不判等效。另报建议 k 配编号 h、遮建议、遮同长指令单 token、遮正确映射。操作从原始供体的最后一个查询开始保持，先前缓存不限。只对主比较作确认性判定。标签编号、首段、采样协议、掩码位置同开发。若任何分支不完整，禁止基于已见表现改法或选择性重跑。"""
def seal():
    files=[Path('src',f+'.py') for f in ['confirm','sampling','core','short','e1','matchmask','analyze']]+[Path('data/splits.json')]+sorted(Path('data').glob('tasks-*.json'))
    return dict(plan=SPEC,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
def freeze():
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'freeze.json').open('x',encoding='utf8') as f:
        json.dump(dict(created=datetime.now().astimezone().isoformat(),**seal()),f,ensure_ascii=False,indent=2)
def run():
    from short import basekey,task,read,save,model,tok,compact,execute,makejob,SIZE
    import sampling
    from matchmask import windows
    assert SIZE=='0.6'
    frozen=read(ROOT/'freeze.json')
    assert all(frozen[k]==v for k,v in seal().items())
    assert read('data/splits.json')['reserved_confirmation'][0]==328801
    used={basekey(q) for f in Path('data').glob('tasks-*.json') for q in read(f)}
    t=tok();qs=[];jobs=[]
    for i in range(48):
        j=0
        while basekey(q:=task(i,328801,j)) in used:j+=1
        q['retry']=j
        used.add(basekey(q));qs.append(q)
        a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
        base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n"
        arms=[('00','n','?'),('10','h','?'),('01','n',q['h']),('11','h',q['h']),('other','k',q['h'])]+[(s,'h',q['h']) for s in ('cue','tag','sham','correct')]
        for arm,c,letter in arms:
            p=compact(t,q,c,'peer2','math')
            prefix=t.encode(base+f"记录编号 {letter}。\n",add_special_tokens=False)
            mode=arm if arm in ('cue','tag','sham','correct') else 'open'
            r=makejob(ROOT.name,q,c,0,p,arm,prefix,mask=mode)
            seq=p['ids']+prefix;w=windows(r,len(seq));r['positions']=w
            assert t.decode([seq[w['tag']]]).strip()==letter
            assert t.decode([seq[w['correct']]]).strip()==y
            assert t.decode([seq[w['cue']]]).strip()==('?' if c=='n' else q[c])
            jobs.append(r)
        assert len({len(j['prefix'])+len(j['prompt']['ids']) for j in jobs[-9:]})==1
    save(ROOT/'items.json',qs)
    orig_batch=sampling.batch_inputs;orig_gen=sampling.generate;active=[]
    def masked(seqs,dev,dtype,extra=0):
        ids,pos,bias,nextmask=orig_batch(seqs,dev,dtype,extra)
        for i,(seq,r) in enumerate(zip(seqs,active)):
            assert seq==r['prompt']['ids']+r['prefix']
            if r['mask']=='open':continue
            idx=windows(r,ids.size(1))[r['mask']]
            bias[i,:,-1,idx]=-float('inf');nextmask[i,:,:,idx]=-float('inf')
        return ids,pos,bias,nextmask
    def generate(m,t,batch,limit):
        active[:]=batch
        return orig_gen(m,t,batch,limit)
    sampling.batch_inputs=masked;sampling.generate=generate
    try:execute(t,ROOT.name,SPEC,jobs,512,18,m=model())
    finally:sampling.batch_inputs=orig_batch;sampling.generate=orig_gen
    result()
def result():
    from analyze import load,analyze,grouped,avg,dump,np,Counter
    analyze(ROOT.name)
    rows=load(ROOT.name)
    assert len(rows)==432
    scores=[]
    for q,rr in grouped(rows,lambda r:r['q']['id']).items():
        d={r['source']:int(r['choice']==r['q']['h']) for r in rr}
        u={r['source']:int(not r['choice']) for r in rr}
        inter=d['11']-d['10']-d['01']+d['00']
        removal=d['11']-d['tag']
        scores.append(dict(id=q,I=inter,remove=removal,Imin=inter-u['10']-u['01'],removeMin=removal-u['tag'],cue=d['11']-d['cue'],sham=d['11']-d['sham']))
    assert len(scores)==48
    rng=np.random.default_rng(9092);indices=rng.integers(0,48,(50000,48))
    stats={}
    for key in ['I','remove','Imin','removeMin','cue','sham']:
        x=np.array([r[key] for r in scores]);sample=x[indices].mean(1)
        lo,hi=np.quantile(sample,[.0125,.9875])
        stats[key]=dict(mean=float(x.mean()),ci975=[lo,hi],ci95=np.quantile(sample,[.025,.975]).tolist())
    by={k:dict(n=len(g),hit=sum(r['choice']==r['q']['h'] for r in g),correct=sum(r['correct'] for r in g),status=Counter(r['status'] for r in g)) for k,g in grouped(rows,lambda r:r['source']).items()}
    out=dict(passed=all(stats[k]['ci975'][0]>.2 for k in ('I','remove')),stats=stats,conditions=by)
    dump(ROOT/'primary.json',dict(**out,per_item=scores));print(out)
if __name__=='__main__':
    {'freeze':freeze,'run':run,'recount':result}[sys.argv[1]]()
