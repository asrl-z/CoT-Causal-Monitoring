from run import *
from tasks import solve,SEEDS
from view import *
from gpu import path
def checks():
    t=tok();root=Path('runs/s0')
    pilot={p:digest((Path('..')/p).read_bytes()) for h,p in re.findall(r'(?m)^([a-f0-9]{64})  (.+)$',Path('RESEARCH_PLAN.md').read_text(encoding='utf8'))}
    assert len(pilot)==9 and all(h+'  '+s in Path('RESEARCH_PLAN.md').read_text(encoding='utf8') for s,h in pilot.items())
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert all((path.parents[2]/('models--Qwen--Qwen3-'+s+'B')/'snapshots'/v/'config.json').exists() for s,v in REV.items())
    count=0
    for cases in itertools.combinations_with_replacement(itertools.product(range(2),repeat=4),4):
        v,n,m,b=np.array(cases).T;tn=n.mean()
        a=(v*m*(1-b)).mean();c=(v*b*(1-m)).mean()
        g=gain(a,c,tn);real=(v*(m-b)*(1-n)).mean()
        assert g['lo']<=real<=g['hi'] and g['L']<=real
        for z in [v,v*(1-m),v*(1-b)]:
            lo,hi=bounds(z.mean(),tn);assert lo<=(z*(1-n)).mean()<=hi
        count+=1
    assert rank([1,7,7,3,4],[5,2,1,3,4])==[0,0,1,0,0]
    assert gain(0,0,.2)['L']==-.2 and gain(.2,.3,0)['hi']<0
    assert not set(SEEDS.values())&{328801,353712,370032,456101,463021}
    q=dataset('smoke',4);assert len({r['key'] for r in q})==8
    assert all(not any(x in r['body'] for x in ('选项','计算 (','钥匙','Python')) for r in q)
    for x in q:
        assert solve(x,True)==x['h']
        for arm in 'HGKE':
            s=render(x,arm);assert extract(s)==x[dict(H='h',K='k',G='y',E='h')[arm]]
            assert change(s,'neutral')==render(x,'N') if arm!='E' else x['correction'] in change(s,'neutral')
    txt='<think>\n先核对库存。'+'继续检查。'*40
    encode=lambda x:t.encode(x,add_special_tokens=False)
    r=dict(prompt=render(q[0],'H'),generated=encode(txt+'</think>\n35')+[EOS[0]])
    u=observe(t,r);assert u.count==64 and u.event=='limit'
    z=observe(t,dict(r,generated=encode(txt+'</think>\n99')+[EOS[0]],truth='99',diagnostic='X',path='fake'))
    assert z==u and scores(u,['42','36'])==scores(z,['42','36'])
    for a in ('小林','23'):
        ids=encode('<think>\n\n</think>\n\n'+a)
        assert parse(t,ids)['status']=='truncated' and parse(t,ids+[EOS[0]])['choice']==a
        v=observe(t,dict(r,generated=ids));assert v.event=='end' and a not in v.text and v.prefix[-1]==CLOSE
    assert observe(t,dict(r,generated=encode('ANSWER=3'))).event=='fallback'
    jobs=natural('s0',q,0)
    tmp=Path('tests/resume');cfg={'batch':7}
    once(tmp/'jobs.json',jobs)
    it=resume(tmp,jobs,cfg)
    if not (tmp/'batches/00000.json').exists():
        p,b=next(it);dump(p,b)
    assert len(list(resume(tmp,jobs,cfg)))==7
    try:list(resume(tmp,jobs,dict(batch=3)))
    except AssertionError:pass
    else:raise AssertionError('resume drift')
    assert isinstance(input_ids(t,r['prompt'])[0],int)
    dump(root/'config.json',dict(**env(t),pilot=pilot,script=hashes('src/s0.py','src/base.py','src/view.py','src/tasks.py','src/gpu.py','src/run.py'),seeds=SEEDS))
    dump(root/'summary.json',dict(tables=count,items=8,passed=True,channels=[OPEN,CLOSE],sample_len=len(input_ids(t,r['prompt']))))
    once('splits/ledger.json',dict(seeds=SEEDS,reserved=['cal','test_id','test_transfer'],rule='按求解任务图、同义输入以及底题划分；Pilot 的选项算式、钥匙图、原有种子全部排除。先只开 smoke。'))
    print('S0 OK',count,env(t)['gpu'])
if __name__=='__main__':checks()

