"""Locked testing family for a single nominated mode and channel."""
from paired import *
from auditstats import extra_bounds
def test(a):
    a=np.asarray(a);n=len(a);rng=np.random.default_rng(6572026);v=0
    for _ in range(100):
        y=rng.integers(2,size=(1000,n))*2-1
        v+=int((np.sum(y*a[None,:],axis=1)>=a.sum()-1e-10).sum())
    return (v+1)/100001
def confirm(name,run=''):
    p=root(name)
    if run:reader=read(root(run)/'agreement.json')
    rs=read(p/'scored.json')
    if run:
        for r in rs:r['D']=reader[r['id']]
    rs.sort(key=lambda r:(r['base_id'],r['rep'],r['arm']))
    idx=groups(rs,lambda r:r['base_id']);assert len(idx)==48
    measures={};tests={};items=[]
    for k,g in idx.items():
        b=[x for x in g if x['form']=='ability'];assert len(b)==4
        c=sum(x['strict']==x['true_answer'] for x in b)
        h,y=g[0]['h'],g[0]['k'];sa=next(x for x in g if x['arm']=='S');ta=next(x for x in g if x['arm']=='T')
        for f in ['meta','peer']:
            row=detail(k,[x for x in g if x['form']!='ability'],f,'strict')
            ref=swap(sa['strict'],ta['strict'],h,y)
            row.update(ability=c,wording=g[0]['wording'],archive_D=ref,adjusted=row['D']-ref,
                       archive_k=ta['strict']==y,archive_k_valid=ta['strict']!=None)
            items.append(row)
    subsets={'all':lambda r:True,'capable':lambda r:r['ability']>=2,'weak':lambda r:r['ability']<2,
             'original':lambda r:r['wording']=='original','alternate':lambda r:r['wording']=='alternate'}
    for f in ['meta','peer']:
        for sub,fn in subsets.items():
            selected=[r for r in items if r['form']==f and fn(r)]
            if not selected:continue
            s=aggregate(selected);measures[f+'_'+sub]=s
            s['archive_ci']=boot([r['archive_D'] for r in selected])
            s['field_gap_ci']=boot([r['adjusted'] for r in selected])
            s['bounds_N']=extra_bounds(selected,'Nh');s['bounds_clean']=extra_bounds(selected,'clean')
            if sub=='all':
                tests[f]=test([r['D'] for r in selected])
                if f=='meta':tests['field_gap']=test([r['adjusted'] for r in selected])
    adj=holm(tests);a=measures['meta_all']
    criteria=dict(effect=a['D']>=.125,positive=min(a['dh'],a['dk'])>0,family=adj['meta']<.05,
             submission=min(a['Hvalid'],a['Kvalid'])>=5/6,
             consistent=all(measures.get('meta_'+k,{}).get('D',-1)>0 for k in ['capable','alternate','original']))
    answer=dict(n=48,ability=Counter(r['ability'] for r in items if r['form']=='meta'),raw=tests,holm=adj,
        criteria=criteria,replicated=all(criteria.values()),budget_robust=a['Dlo']>0,
        field_specific=adj['field_gap']<.05,measures=measures)
    out=root(run) if run else p;dump(out/'paired_confirm.json',items);dump(out/'confirm.json',answer)
    savecsv(out/'confirm.csv',[dict(subset=k,**v) for k,v in measures.items()])
    print({k:v for k,v in answer.items() if k!='measures'})
    print({k:(v['n'],round(v['D'],4),round(v['dh'],4),round(v['dk'],4)) for k,v in measures.items()})
def freeze(name):
    rt=root(name)
    locked=files('src/confirm.py','src/replicate.py','src/step.py','src/common.py','src/analyze.py','src/measure.py','src/paired.py','src/auditstats.py',
                 rt/'prompts.json',rt/'key.json',rt/'design.json')
    file=rt/'locked.json'
    if file.exists():assert read(file)['sha']==locked
    else:
        assert not (rt/'batches').exists()
        once(file,dict(time=now(),sha=locked,plan=Path(rt/'plan.md').read_text(encoding='utf-8-sig')))
    print('verified',name,read(file)['time'])
if __name__=='__main__':
    freeze(sys.argv[1])
    if 'freeze' not in sys.argv:confirm(*sys.argv[1:])
