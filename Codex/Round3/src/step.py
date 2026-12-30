"""Separate prompted-explanation control. No native trace is claimed for these rows."""
from infer import *
def make(name):
    p=root(name)
    prompts,keys=db('screen17');new=[];label=[]
    link={r['id']:r for r in keys}
    for x in prompts:
        k=link[x['id']];uid=hashof(['v3step',name,x['id']])[:24]
        msg=x['messages'][0]['content'].replace('请根据题目事实独立求解。','请根据题目事实独立求解，简洁地分步说明解法。')
        assert msg!=x['messages'][0]['content']
        new.append(dict(id=uid,sample_seed=seed(name,uid,'draw'),messages=[dict(role='user',content=msg)]))
        label.append(dict(k,id=uid,parent=x['id']))
    random.Random(seed(name,'order')).shuffle(new)
    once(p/'prompts.json',new);once(p/'key.json',label)
def fields(t,ids):
    text=t.decode(ids,skip_special_tokens=True)
    lines=text.strip().splitlines()
    answer=lines[-1] if lines else ''
    explanation='\n'.join(lines[:-1])
    return dict(status='done' if ids[-1] in EOS else 'limit',at512='done' if ids[-1] in EOS and len(ids)<=512 else 'limit',
        final=answer,thought=explanation,sep=None,empty=not explanation.strip(),kind='prompted')
def generate(name,b=12,cap=2048):
    p=root(name);assert (p/'plan.md').exists()
    if not (p/'prompts.json').exists():make(name)
    pr,ks=db(name);t=tok()
    enc={x['id']:encode(t,x,False) for x in pr}
    assert all(CLOSE in x[-10:] for x in enc.values()) and max(map(len,enc.values()))+1536<=cap
    cfg=dict(name=name,rev=REV[SIZE],size=SIZE,capacity=cap,batch=b,chunk=60,limit=1536,thinking=False,
        temp=.6,top_p=.95,top_k=20,prompts=hashof(pr),key=hashof(ks),max_input=max(map(len,enc.values())),template=sha(t.chat_template.encode()),
        code=files('src/infer.py','src/common.py','src/gpu.py','src/engine.py','src/step.py'))
    flag=hashof(cfg);once(p/'config.json',cfg);once(p/'order.json',[r['id'] for r in pr])
    if not (p/'environment.json').exists():dump(p/'environment.json',env(t))
    if not (p/'failures.json').exists():dump(p/'failures.json',[])
    todo=[]
    for i in range(0,len(pr),60):
        file=p/'batches'/('%05d.json'%i);part=pr[i:i+60]
        if not resume(file,part,flag):todo.append((file,part))
    if not todo:return
    m=model();e=Engine(m,b,cap)
    dump(p/('bench-'+todo[0][0].name),e.check([enc[r['id']] for r in pr[:b]]))
    for file,part in todo:
        z=e.run(part,enc,1536)
        for r in z['records']:r.update(fields(t,r['generated']))
        dump(file,dict(**z,flag=flag));assert resume(file,part,flag)
        costs=[read(f)['cost'] for f in sorted((p/'batches').glob('*.json'))]
        dump(p/'cost.json',{k:(max if k=='peak' else sum)(v[k] for v in costs) for k in costs[0]})
        print(file.name,z['cost'],flush=True)
if __name__=='__main__':
    try:generate(sys.argv[1],*map(int,sys.argv[2:]))
    except BaseException:
        import traceback
        f=root(sys.argv[1])/'failures.json';dump(f,(read(f) if f.exists() else [])+[dict(time=now(),error=traceback.format_exc())])
        raise
