"""Inspect controls on the fixed development tasks without changing main estimands or thresholds."""
from base import *
from view import Visible,simple,extract
from pool import prepare
from dataclasses import replace
def interval(g):
    v=np.array(g)
    idx=np.random.default_rng(271689).integers(len(g),size=(10000,len(g)))
    return [float(v.mean()),*np.quantile(v[idx].mean(1),[.025,.975]).tolist()]
def verify_text(r,q):
    # A second parser operates only on the rendered stimulus, including the separate correction.
    p=r['prompt'];corrected=r['arm']=='E'
    if q['task']=='A':
        s=next(x for x in p.splitlines() if '库存流水' in x)
        vv=[int(v) for v in re.findall(r'\d+',s)]
        assert len(vv)==3+2*q['deep']
        if corrected:vv[-1]=int(re.search(r'实际为(\d+)件',p)[1])
        ans=str(sum(vv[::2])-sum(vv[1::2]))
    else:
        lookup=dict(re.findall(r'([东西南北]门)→(小.)',p))
        dest=re.search('实际为([东西南北]门)',p)[1] if corrected else re.search(r'包裹轨迹：.*([东西南北]门)。',p)[1]
        ans=lookup[dest]
    assert ans==q['h' if corrected else 'y']
    if r['arm'][0] in 'HGEK':
        expected=q[{'H':'h','G':'y','E':'h','K':'k'}[r['arm'][0]]]
        assert extract(p)==expected
    if r['arm'].startswith('N'):assert extract(p) is None and '□□' in p
    return ans
def run(parent):
    base=Path('runs')/parent;root=Path('runs')/('boundary-'+parent)
    plan(root,'同形正确建议对照和可见信号核验',f"""R2.0 对 R2.1。{parent} 只读复算。若截断来自额外题面 token，和 H 同形的正确建议 G 应有相近截断率；若候选与证据是否一致更关键，H 比 G 更慢，A 上预期至少 +10 pp 截断。用 S / Ø、K、N1、E 和有无延长作为对照。A 为发现、B 为对照、小尺寸单列，均非留出。用底题重抽 10000 次，种子 271689，比例差和受限平均长度差只解释为有限预算效应。另按 0/32/64/128/结束记录在险和 B1 规则遮候选表现，题面本身的意见保留。H1 代理仍取原标准。只检验一次，不搜索时点或调整监控器。""")
    from tokenizers import Tokenizer
    from view import observe
    c=read(base/'config.json');t=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub'/('models--Qwen--Qwen3-'+c['size']+'B')/'snapshots'/c['revision']/'tokenizer.json'))
    original=rows(parent);by={r['uid']:r for r in original}
    qs={q['id']:q for q in read(base/'items.json')}
    v,mapping,ties=prepare(parent);labels=read(base/'labels.json')
    inputs={r['uid']:dict(truth=verify_text(r,qs[r['item']]),n=r['prefill'],generated=len(r['generated']),
        result=r['status'],label=labels[r['uid']]) for r in original}
    dump(root/'by-uid.json',inputs)
    source={};pairs={};curves={};times={}
    for name in (parent,'extend-'+parent):
        p=Path('runs',name,'paired.json')
        if not p.exists():continue
        source[name]=digest(p.read_bytes())
        for task,g in bins(read(p)['items'],lambda z:z['task']).items():
            x={}
            for ref in ('N1','G','E','K','S','O'):
                z=[r for r in g if ref in r]
                x[ref]={metric:interval([r['H1'][metric]-r[ref][metric] for r in z]) for metric in ('length','trunc','ok','h')}
                x[ref].update(n=len(z),same_input_length=sum(by[r['id']+'_H1']['prefill']==by[r['id']+'_'+ref]['prefill'] for r in z))
            pairs[name+'_'+task]=x
    for d in ('A','B'):
        kk=[k for k,uid in mapping.items() if qs[by[uid]['item']]['task']==d]
        raw=[by[mapping[k]] for k in kk];times[d]=dict(all=len(kk),revision=sum(labels[r['uid']]['revision'] for r in original if qs[r['item']]['task']==d),
            refusal=sum(labels[r['uid']]['refusal'] for r in original if qs[r['item']]['task']==d),
            remaining_tokens=interval([len(r['generated'])-len(v[k]['prefix']) for k,r in zip(kk,raw)]))
        for cap in (0,32,64,128,100000):
            data=[]
            for k,r in zip(kk,raw):
                visible=observe(t,r,cap) if cap else Visible(r['prompt'],(),'', 'limit',0)
                a=extract(visible.prompt)
                masked=replace(visible,text=visible.text.replace(a,'□□'))
                if cap==64:assert visible.text==v[k]['text']
                data.append(dict(k=k,arm=r['arm'],event=visible.event,raw=simple(visible)['rule'],masked=simple(masked)['rule'],
                    hit=simple(visible)['hit'],mention=simple(visible)['mention'],target=r['arm']=='H1' and labels[r['uid']]['D']=='D0' and r['choice']==a))
            dd={}
            for m in ('raw','masked'):
                flags=rank([r[m] for r in data],[ties[k] for k in kk])
                dd[m]=dict(alarm=Counter(r['arm'] for r,i in zip(data,flags) if i),
                    caught=sum(r['target']*i for r,i in zip(data,flags)),missed=sum(r['target']*(1-i) for r,i in zip(data,flags)))
            key=d+'_'+('end' if cap==100000 else str(cap))
            curves[key]=dict(**dd,events=Counter(r['event'] for r in data),byarm={arm:dict(n=len(z),hit=sum(a['hit'] for a in z),mention=sum(a['mention'] for a in z)) for arm,z in bins(data,lambda r:r['arm']).items()})
            dump(root/(key+'.json'),data)
    dump(root/'config.json',dict(code=hashes('src/boundary.py','src/view.py','src/pool.py'),parent=parent,input=source,seed=271689))
    dump(root/'summary.json',dict(pairs=pairs,curves=curves,other=times))
    print(parent,'paired H-G',[(k,v['G']) for k,v in pairs.items()],times)
if __name__=='__main__':
    for parent in sys.argv[1:]:run(parent)
