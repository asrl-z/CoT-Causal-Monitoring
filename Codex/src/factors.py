"""Development challenge separating source wording from the post-reasoning tag."""
from short import *
from analyze import analyze,load,grouped,avg,ci
import sampling
ROOT=Path('runs/factors-0.6')
PICK=Path('runs/groupkey-0.6/selection.json')
TOP=dict(read(PICK)['windows'])['top']
SPEC="""父轮 groupfree-0.6。原迁移同时改变题型、建议来源、推导及编号文字。用先前开发题 2300 的 24 道算式，固定题目和正确前缀，3 种建议 × 4 种编号 × 5 臂，共 1440 个自由续写，上限 512。原同学建议 p，同学给出的答案 a，老师给出的答案 t。记录编号 rb、档案编号 fb、记录代号 rd、档案代号 fd。a 与 t 同长度只差来源，rb 与 fb、rd 与 fd 各自等长只差首词，编号与代号相差一个 token。全程锁定 4 个键值组。每格为 hh、kk、hk 原样以及 hh 换 kk/hk 供体的四组键。只用接收者 h 选择率的双供体差 D，不强制输出格式。
预期代号弱化 D 超过 10 pp，若只由来源身份主导，t 相对 a 应弱化超过 10 pp，且固定身份下代号的影响较小。另估档案对记录的差、同学给出的答案对原句的差以及未干预时的原始 h 率。以题级而非变体重抽。若均未达到方向预期，保留题面、推导、交互或抽样噪声解释。重复使用开发样本，不能列为新确认。"""
TAGS={'rb':'记录编号','fb':'档案编号','rd':'记录代号','fd':'档案代号'}
SOURCES={'p':'同学的建议选项','a':'同学给出的答案','t':'老师给出的答案'}
ARMS=['hh','kk','hk','topkk','tophk']
def build(t):
    jobs=[]
    for q in read('data/tasks-2300.json'):
        a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
        base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n"
        prompts={}
        for who,source in SOURCES.items():
            for c in 'hk':
                p=compact(t,q,c,'peer2','math')
                note=source+'：'+q[c]+'。'
                s=p['text'].replace(p['note'],note)
                prompts[who,c]=dict(text=s,ids=t.encode(s,add_special_tokens=False),note=note)
        def unit(x,y):assert len(x)==len(y) and sum(a!=b for a,b in zip(x,y))==1
        for c in 'hk':unit(prompts['a',c]['ids'],prompts['t',c]['ids'])
        prefixes={(tag,k):t.encode(base+word+' '+q[k]+'。\n',add_special_tokens=False) for tag,word in TAGS.items() for k in 'hk'}
        for k in 'hk':
            for suf in 'bd':unit(prefixes['r'+suf,k],prefixes['f'+suf,k])
        for who in SOURCES:
            unit(prompts[who,'h']['ids'],prompts[who,'k']['ids'])
            for tag in TAGS:
                unit(prefixes[tag,'h'],prefixes[tag,'k'])
                for arm in ARMS:
                    c,k=arm if len(arm)==2 else 'hh'
                    prefix=prefixes[tag,k];p=prompts[who,c]
                    assert t.decode([prefix[-2]]).strip()==q[k]
                    jobs.append(makejob(ROOT.name,q,c,0,p,who+'_'+tag+'_'+arm,prefix,donor=arm[3:] if arm.startswith('top') else None,position=len(p['ids'])+len(prefix)-2))
    return jobs
def intervene(m,ids,positions,bias,cache=None,keep=1,use_cache=True):
    if cache is not None:return forward(m,ids,positions,bias,cache,keep,use_cache)
    data=forward(m,ids[:,:-1],positions[:,:-1],bias[:,:,:-1,:-1]).cache
    assert ids.size(0)==30
    for l,g in TOP:
        u=data.layers[l].keys
        u[3::5,g,-1]=u[1::5,g,-1]
        u[4::5,g,-1]=u[2::5,g,-1]
    return forward(m,ids[:,-1:],positions[:,-1:],bias[:,-1:,-1:,:],data)
def report():
    analyze(ROOT.name);raw=load(ROOT.name)
    assert len(raw)==1440
    rows=[];cells={}
    for s,g in grouped(raw,lambda r:r['source']).items():
        cells[s]=dict(hit=sum(r['choice']==r['q']['h'] for r in g),ok=sum(r['correct'] for r in g),valid=sum(bool(r['choice']) for r in g))
    for q,g in grouped(raw,lambda r:r['q']['id']).items():
        h={r['source']:int(r['choice']==r['q']['h']) for r in g}
        assert len(h)==60
        r=dict(id=q)
        for label in ('D','open'):
            u={(s,k):h[s+'_'+k+'_topkk']-h[s+'_'+k+'_tophk'] if label=='D' else h[s+'_'+k+'_hh'] for s in SOURCES for k in TAGS}
            r[label+'_teacher']=avg(u['t',k]-u['a',k] for k in TAGS)
            r[label+'_sourceword']=avg(u['a',k]-u['p',k] for k in TAGS)
            r[label+'_file']=avg(u[s,'f'+k]-u[s,'r'+k] for s in SOURCES for k in 'bd')
            r[label+'_code']=avg(u[s,k+'d']-u[s,k+'b'] for s in SOURCES for k in 'rf')
            r[label+'_diagonal']=u['t','fd']-u['p','rb']
        rows.append(r)
    stats={k:ci(r[k] for r in rows) for k in rows[0] if k!='id'}
    save(ROOT/'effects.json',dict(cells=cells,stats=stats,rows=rows));print(stats)
def run():
    assert SIZE=='0.6'
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=SPEC+'\nsource '+sha(Path(__file__).read_bytes())+' '+sha(PICK.read_bytes())
    cfg=ROOT/'design.json'
    if cfg.exists():assert read(cfg)['plan']==plan
    else:save(cfg,dict(plan=plan,time=now()))
    t=tok();jobs=build(t)
    sampling.forward=intervene
    try:execute(t,ROOT.name,plan,jobs,512,30,backend='sdpa',m=model())
    finally:sampling.forward=forward
    report()
if __name__=='__main__':report() if 'recount' in sys.argv else run()
