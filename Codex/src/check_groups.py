"""Independent group selection and transfer check using raw logit pairs."""
from analyze import *
root=Path('runs/groupkey-0.6')
def recover(stage):
    out={};cost=0;peak=0;mass=[]
    for f in sorted((root/stage).glob('*.json')):
        r=read(f);q=r['q']
        assert q['id']==r['id']
        i='ABCD'.index(q[r['target']]);y='ABCD'.index(q['y'])
        a,b,c=r['source']
        assert len(a)==len(b)==len(c) and sum(j!=k for j,k in zip(b,c))==1
        assert a[:-1]==c[:-1] and b[-1]==c[-1]!=a[-1]
        vals={}
        for row in r['values']:
            v=np.array(row['output']);assert v.shape==(2,9)
            diff=(v[:,i]-v[:,y])@np.array([1.,-1.])
            assert row['delta']==diff
            vals[row['window']]=float(diff)
            if row['window']=='none':
                assert (v[0]==v[1]).all()
                mass.append(v[0,8])
        assert len(vals)==len(r['values'])
        out[(r['id'],r['target'])]=vals
        cost+=r['seconds'];peak=max(peak,r['peak_mib'])
    return out,dict(seconds=cost,peak_mib=peak,mean_candidate_mass=avg(mass),min_candidate_mass=min(mass),median_candidate_mass=float(np.median(mass)))
if __name__=='__main__':
    assert read(root/'plan.json')['source']==hashlib.sha256(Path('src/groupkey.py').read_bytes()).hexdigest()
    s=read(root/'selection.json');report=read(root/'summary.json')
    x,a=recover('screen');z,b=recover('transfer')
    assert len(x)==16 and len(z)==24 and {k for k,_ in x}.isdisjoint(k for k,_ in z)
    f={k:avg(r[k] for r in x.values()) for k in next(iter(x.values())) if k not in ('l0','none')}
    assert f==s['screen'] and len(f)==112
    win=[list(map(int,k.split('_'))) for k in sorted(f,key=f.get,reverse=True)[:4]]
    assert win==report['winners']==dict(s['windows'])['top']
    for j in range(1,8):
        assert [[l,(g+j)%8] for l,g in win]==dict(s['windows'])['shift'+str(j)]
    per={}
    for q in sorted({q for q,k in z}):
        v={c:(z[q,'h'][c]+z[q,'k'][c])/2 for c in z[q,'h']}
        v['control']=sum(v['shift'+str(i)] for i in range(1,8))/7
        v['difference']=v['top']-v['control'];per[q]=v
    assert len(per)==12
    for name,e in report['stats'].items():
        assert np.isclose(e['mean'],avg(row[name] for row in per.values()))
        assert np.allclose(e['interval'],ci(r[name] for r in per.values())['interval'])
    dump('reports/group-audit.json',dict(screen=a,transfer=b,coverage_before_selection=s['time'],by_item=per))
    print(win,a,b)
