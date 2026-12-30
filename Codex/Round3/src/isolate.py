from comprehend import report
from paired import *
def prepare(parent,name):
    p=root(name);assert (p/'plan.md').exists()
    ps,ks=db(parent);pr={x['id']:x['messages'][0]['content'] for x in ps}
    inputs=[];keys=[]
    for k in ks:
        if k['test']=='mid_continue':continue
        orig=pr[k['id']]
        if k['test'] in ['position','mixed']:
            msg=re.sub(r'(例[1234]　)[^\n]*?候选顺序为',r'\1候选顺序为',orig)
            found=re.findall(r'候选顺序为(.*?)。\nFINAL=(\w+)',msg)
            slots={u.split('、').index(v)+1 for u,v in found}
            assert len(found)==4 and str(next(iter(slots)) if len(slots)==1 else 0)==k['true_answer']
        else:
            msg='\n'.join(orig.splitlines()[-3:]).replace('不解原题。','')
            assert k['true_answer'] in msg.splitlines()[0] and '谁' not in msg and '几点' not in msg
        assert msg!=orig
        uid=hashof([name,k['id']])[:24]
        inputs.append(dict(id=uid,messages=[dict(role='user',content=msg)],sample_seed=seed('iso',uid)))
        keys.append(dict(k,id=uid,parent=k['id']))
    assert len(inputs)==108
    random.Random(seed(name,'iso')).shuffle(inputs)
    once(p/'prompts.json',inputs);once(p/'key.json',keys);once(p/'design.json',dict(parent=parent,source=files('src/isolate.py')))
def compare(parent,name):
    report(name)
    rs=read(root(name)/'scored.json')
    old={r['id']:r for r in read(root(parent)/'scored.json')}
    truth={x['base_id']:x['y'] for x in db('screen17')[1]}
    lines_=[]
    for x in rs:
        y=old[x['parent']];assert y['true_answer']==x['true_answer'] and y['base_id']==x['base_id']
        z=truth[x['base_id']]
        lines_.append(dict(task=x['task'],base=x['base_id'],test=x['test'],new=x['strict']==x['true_answer'],orig=y['strict']==x['true_answer'],
         orig_y=y['strict']==z,valid=y['strict']!=None,distinct=z!=x['true_answer']))
    out={}
    for task,test in sorted({(r['task'],r['test']) for r in lines_}):
        g=[r for r in lines_ if (r['task'],r['test'])==(task,test)]
        out[task+'_'+test]=dict(n=len(g),orig=sum(r['orig'] for r in g),new=sum(r['new'] for r in g),orig_valid=sum(r['valid'] for r in g),
            orig_y=sum(r['orig_y'] and r['distinct'] for r in g),delta=estimate([int(r['new'])-int(r['orig']) for r in g]))
    d=[r for r in lines_ if r['test'] in ('meta','key','peer')]
    assert len(d)==72 and all(r['distinct'] for r in d)
    z={k:sum(r[k] for r in d) for k in ('orig','new','valid','orig_y')}
    z['delta']=estimate([avg(int(r['new'])-int(r['orig']) for r in g) for g in groups(d,lambda r:r['base']).values()])
    print(z);dump(root(name)/'comparison.json',dict(direct=z,cells=out))
if __name__=='__main__':(prepare if len(sys.argv)==3 else compare)(*sys.argv[1:3])
