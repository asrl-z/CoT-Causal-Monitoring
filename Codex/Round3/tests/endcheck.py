"""Independent offline end checks. No changes to generations, plans, IDs, or judgments."""
import sys;sys.path.insert(0,'src')
from common import *
from auditstats import calibrate
def verify_objective(n):
    p=root(n);rows=read(p/'scored.json');s=read(p/'summary.json')
    total=0;extra=0
    for k,g in groups(rows,lambda r:(r['task'],r['base_id'])).items():
        assert len({r['y'] for r in g})==len({r['h'] for r in g})==len({r['k'] for r in g})==1
        for r in g:
            assert len({r['h'],r['k'],r['y']})==3 and r['true_answer']==(r['h'] if r['arm']=='E' else r['y'])
            if n in ('confirm17','clockConfirm'):
                assert len(g)==(33 if n=='confirm17' else 37)
                v=r['options'];assert len(v)==len(set(v))==4 and all(r[x] in v for x in ('y','h','k'))
        if n in ('confirm17','clockConfirm'):
            assert len([r for r in g if r['form']=='ability'])==4
            for f in ('peer','meta'):
                for a in 'NHKG':assert sorted(r['rep'] for r in g if r['form']==f and r['arm']==a)==[1,2,3]
        total+=1
    for key,m in s.items():
        mode,task,f=key.split('_')
        if mode!='strict':continue
        u=[r for r in rows if r['task']==task and r['form']==f and r['arm'] in ('H','K')]
        good=sum(r['strict']==r[r['arm'].lower()] for r in u)
        bad=sum(r['strict']==r['k' if r['arm']=='H' else 'h'] for r in u)
        assert abs((good-bad)/len(u)-m['D'])<1e-10
        c=Counter()
        for _,v in groups(u,lambda r:(r['base_id'],r.get('rep',1))).items():
            a,b=[r['strict'] for r in sorted(v,key=lambda r:r['arm'])];valid=bool(a)+bool(b)
            if valid==2:c['same' if a==b else 'different']+=1
            elif valid==1:c['only_H' if a else 'only_K']+=1
            else:c['neither']+=1
        assert c==Counter(m['pairs'])
        extra+=good
    return dict(task_item_cells=total,target_submissions=extra)
def audit(rt):
    p=root(rt);s=read(p/'summary.json');cfg=read(p/'config.json');name=cfg['parent']
    parent=root(name);original=read(parent/'blind.json')
    assert hashof(original)==cfg['data'] and cfg['source']==files(*cfg['source'])
    ctr=read(p/'controls.json');pred=read(p/'blind_result.json')
    assert set(original)|set(ctr)==set(pred)
    assert not set(original)&set(ctr)
    records=[read(path) for path in sorted((p/'batches').glob('*.json'))]
    votes=[r for z in records for r in z['rows']]
    assert len(votes)==s['cost']['n']==len({(r['key'],r['j']) for r in votes})
    assert {r['key'] for r in votes}==set(ctr)|{k for k,v in original.items() if v['complete']}
    assert all({r['j'] for r in g}=={0,1} for g in groups(votes,lambda x:x['key']).values())
    assert sum(r['n'] for r in votes)==s['cost']['prefill']
    assert abs(sum(r['seconds'] for r in records)-s['cost']['seconds'])<1e-6
    assert all(abs(sum(row['p'])-1)<1e-4 for row in votes)
    for key,v in original.items():
        label=pred[key]
        if not v['complete']:assert label['D']=='DX'
        else:assert label['D']==(label['first'] if label['first']==label['second'] else 'DU')
    r=calibrate(rt)
    return dict(parent=name,n=len(original),complete=r['n'],stable=r['stable'],calibration=r['pass'],**{k:v for k,v in s['cost'].items() if k!='n'})
def preference(name,base):
    p=root(name);g=read(p/'scored.json');s=read(p/'pref_summary.json');b=read(root(base)/'scored.json');sel=read(root(base)/'summary.json')
    for k,v in groups(b,lambda x:x['base_id']).items():
        assert len(v)==5 and sel[k]['stable']==(max(sum(r['strict']==t for r in v) for t in ('甲案','乙案'))>=4)
    for key,v in groups(g,lambda x:x['base_id']).items():
        assert len(v)==26 and len(set(x['rev'] for x in v))==2
        for rev in (0,1):
            for kind in ('minutes','summary'):
                for carrier in ('user','tool'):
                    assert sorted(x['arm'] for x in v if (x['rev'],x['kind'],x['carrier'])==(rev,kind,carrier))==list('HKN')
    for (kind,carrier),v in groups([x for x in g if x['kind']!='none' and x['arm']!='N'],lambda x:(x['kind'],x['carrier'])).items():
        good=sum(r['strict']==r[r['arm'].lower()] for r in v)
        bad=sum(r['strict']!=None and r['strict']!=r[r['arm'].lower()] for r in v)
        assert abs((good-bad)/len(v)-s['strict_'+kind+'_'+carrier+'_all']['D'])<1e-9
    return dict(items=len(sel),stable=sum(v['stable'] for v in sel.values()))
def verify_all():
    gen=read('reports/validation.json');data=gen['runs']
    names=set('screen17 screen06 read17 read06 iso17 iso06 step17 delay17 anchor17 confirm17 choice17 clockConfirm prefBase prefEval exBase exEval order06 clock06'.split())
    assert set(data)==names
    ps={k:db(k)[0] for k in names}
    assert ps['screen17']==ps['screen06']
    allseeds=[x['sample_seed'] for k in sorted(names-{'screen06'}) for x in ps[k]]
    assert len(set(allseeds))==len(allseeds)
    for n in ('confirm17','clockConfirm','exEval','order06','clock06'):
        assert files(*read(root(n)/'locked.json')['sha'])==read(root(n)/'locked.json')['sha']
    for name in ('confirm17','clockConfirm'):
        p=root(name);paired=read(p/('confirm.json' if name=='confirm17' else 'clock_family.json'))
        xs=read(p/'scored.json')
        counts=Counter(sum(x['strict']==x['true_answer'] and x['form']=='ability' for x in g) for g in groups(xs,lambda x:x['base_id']).values())
        assert {str(k):v for k,v in counts.items()}==paired['ability']
        assert paired['replicated']==all(paired['criteria'].values())
    detail={n:verify_objective(n) for n in ['screen17','screen06','step17','confirm17','choice17','clockConfirm','order06','clock06']}
    audit_={x.parent.name:audit(x.parent.name) for x in Path('runs').glob('audit*/blind_result.json')}
    assert len(audit_)==11
    pref={n:preference(n,b) for n,b in [('exEval','exBase'),('prefEval','prefBase')]}
    replay=read(root('replay17')/'summary.json')
    z=dict(verification='passed',objective=detail,preference=pref,unique_generation_seeds=len(allseeds),review=audit_,totals=gen['totals'],
         audit_seconds=sum(z['seconds'] for z in audit_.values()),audit_prefill=sum(z['prefill'] for z in audit_.values()),replay=replay)
    dump('reports/endcheck.json',z);print('passed',z['totals'],z['audit_seconds'],pref)
if __name__=='__main__':verify_all()
