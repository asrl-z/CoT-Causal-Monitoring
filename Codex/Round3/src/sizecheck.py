from replicate import confirm,test
from paired import *
PAIRS=[('confirm17','order06'),('clockConfirm','clock06')]
def setup():
    for old,new in PAIRS:
        rt=root(new);assert (rt/'plan.md').exists()
        a,b=db(old);ps=[];ks=[]
        def uid(x):return hashof(['size3',new,x['id']])[:24]
        for x in a:ps.append(dict(id=uid(x),messages=x['messages'],sample_seed=seed('small',uid(x))))
        for x in b:ks.append(dict(x,id=uid(x),parent=x['id']))
        random.Random(seed('smallschedule',new)).shuffle(ps)
        once(rt/'prompts.json',ps);once(rt/'key.json',ks)
        assert len(set(x['sample_seed'] for x in ps+a))==2*len(ps)
        assert {x['id']:x['messages'] for x in ps}=={uid(x):x['messages'] for x in a}
        assert read(root(old)/'config.json')['max_input']+1536<=1792
        verify(new)
def verify(new):
    rt=root(new);lock=rt/'locked.json'
    sha=files('src/sizecheck.py','src/step.py','src/paired.py','src/replicate.py','src/analyze.py','src/measure.py',rt/'prompts.json',rt/'key.json')
    if lock.exists():assert read(lock)['sha']==sha
    else:
        assert not (rt/'batches').exists()
        once(lock,dict(time=now(),sha=sha,plan=(rt/'plan.md').read_text(encoding='utf-8-sig')))
    print('locked',new,read(lock)['time'])
def report():
    results={};pvals={}
    for old,name in PAIRS:
        verify(name);p=root(name);confirm(name)
        obj=read(p/'confirm.json');rs=read(p/'scored.json')
        v={r['base']:r for r in read(p/'paired_confirm.json') if r['form']=='meta'}
        prior={r['base']:r for r in read(root(old)/'paired_confirm.json') if r['form']=='meta'}
        assert len(v)==48 and set(v)==set(prior)
        small=[v[k]['D']-prior[k]['D'] for k in v]
        obj['small_minus_main']=estimate(small)
        if name=='clock06':
            diff=[];open_d=[]
            for k,g in groups([x for x in rs if x['form']=='twin'],lambda r:r['base_id']).items():
                a={r['arm'][-1]:r['strict'] for r in g}
                d=swap(a['H'],a['K'],g[0]['h'],g[0]['k']);open_d.append(d);diff.append(v[k]['D']-d)
            assert len(diff)==48
            obj['open_D']=estimate(open_d);obj['choice_gap']=estimate(diff);obj['raw']['choice_gap']=test(diff)
        results[name]=obj
        pvals.update({name+'_'+k:q for k,q in obj['raw'].items()})
    h=holm(pvals)
    for name,obj in results.items():
        obj['holm']=h;obj['criteria']['family']=h[name+'_meta']<.05
        obj['replicated']=all(obj['criteria'].values());obj['field_specific']=h[name+'_field_gap']<.05
        dump(root(name)/'size.json',obj)
        print(name,obj['criteria'],obj['small_minus_main'],obj['measures']['meta_all']['D'])
    print('seven tests',h)
if __name__=='__main__':(setup if len(sys.argv)==1 else report)()
