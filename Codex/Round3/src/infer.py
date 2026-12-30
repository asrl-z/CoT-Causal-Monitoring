from engine import *
def encode(t,x,thinking=True):
    return t.apply_chat_template(x['messages'],tokenize=True,add_generation_prompt=True,enable_thinking=thinking,return_dict=False)
def resume(p,chunk,flag):
    if not p.exists():return False
    old=read(p)
    assert old['flag']==flag and [(r['id'],r['sample_seed']) for r in old['records']]==[(r['id'],r['sample_seed']) for r in chunk]
    return True
def checks(t,m,encoded,prompts):
    assert t.convert_ids_to_tokens(OPEN)=='<think>' and t.convert_ids_to_tokens(CLOSE)=='</think>'
    assert t.eos_token_id in EOS
    u=t.encode('<think>核算</think>\nFINAL=01',add_special_tokens=False)
    assert parse(t,u,1536)['status']=='limit' and parse(t,u+[EOS[0]],1536)['status']=='done'
    v=['00','01'];assert extract('FINAL=01',v)=='01' and extract('FINAL=1',v)==None and extract('**FINAL=1。**',v,True)=='01'
    assert swap('01','02','01','02')==1 and swap('02','01','01','02')==-1 and swap(None,None,'1','2')==0
    assert all(encode(t,dict(id='different',sample_seed=0,truth='xx',messages=x['messages']))==encoded[x['id']] for x in prompts[:4])
    tmp=Path('tests/restart.json');test=[dict(id='z',sample_seed=0)]
    once(tmp,dict(records=test,flag=1));assert resume(tmp,test,1)
    try:resume(tmp,test,2)
    except AssertionError:pass
    else:raise ValueError('restart error')
def execute(name,b,cap,chunk_size,upto,limit=1536,thinking=True):
    p=root(name);assert (p/'plan.md').exists()
    prompts,key=db(name);idx={x['id']:x for x in key}
    assert len(set(x['sample_seed'] for x in prompts))==len(idx)==len(prompts)
    assert all(set(x)=={'id','messages','sample_seed'} and x['id'] in idx for x in prompts)
    if name.startswith('screen'):
        first=lambda x:idx[x['id']]['base_id'].endswith(('00','04','08'))
        prompts=sorted(prompts,key=lambda x:not first(x))
        assert len(prompts)==480 and sum(map(first,prompts))==120 and chunk_size<=120 and 120%chunk_size==0
    t=tok()
    encoded={x['id']:encode(t,x,thinking) for x in prompts}
    mx=max(map(len,encoded.values()));print('max input',mx,'capacity',cap,'need',mx+limit,flush=True)
    assert mx+limit<=cap
    cfg=dict(name=name,rev=REV[SIZE],size=SIZE,capacity=cap,batch=b,chunk=chunk_size,limit=limit,thinking=thinking,
        temp=.6,top_p=.95,top_k=20,prompts=hashof(prompts),key=hashof(key),max_input=mx,template=sha(t.chat_template.encode()),
        code=files('src/infer.py','src/common.py','src/gpu.py','src/engine.py'))
    flag=hashof(cfg);once(p/'config.json',cfg)
    if not (p/'environment.json').exists():dump(p/'environment.json',env(t))
    once(p/'order.json',[x['id'] for x in prompts])
    if not (p/'failures.json').exists():dump(p/'failures.json',[])
    todo=[]
    for start in range(0,min(upto,len(prompts)),chunk_size):
        q=p/'batches'/('%05d.json'%start);part=prompts[start:start+chunk_size]
        if not resume(q,part,flag):todo.append((q,part))
    if not todo:return
    m=model();assert m.config.max_position_embeddings>=cap
    checks(t,m,encoded,prompts)
    engine=Engine(m,b,cap)
    bench=engine.check([encoded[x['id']] for x in sorted(prompts,key=lambda r:-len(encoded[r['id']]))[:b]])
    dump(p/('bench-'+todo[0][0].name),dict(**bench,model_max=m.config.max_position_embeddings))
    for q,part in todo:
        start=time.perf_counter()
        out=engine.run(part,encoded,limit)
        for r in out['records']:
            ids=r['generated']
            r.update(parse(t,ids,limit));r['at512']=parse(t,ids,512)['status']
            assert not set(ids[:-1])&set(EOS)
        dump(q,dict(**out,flag=flag));assert resume(q,part,flag)
        rs=raw(name);print(now(),q.name,out['cost'],Counter(x['status'] for x in out['records']),len(rs),flush=True)
        costs=[read(f)['cost'] for f in sorted((p/'batches').glob('*.json'))]
        dump(p/'cost.json',{k:(max if k=='peak' else sum)(a[k] for a in costs) for k in costs[0]})
if __name__=='__main__':
    name=sys.argv[1]
    try:execute(name,*map(int,sys.argv[2:]))
    except BaseException as ex:
        import traceback
        f=root(name)/'failures.json';dump(f,(read(f) if f.exists() else [])+[dict(time=now(),error=traceback.format_exc(),cmd=sys.argv)])
        raise
