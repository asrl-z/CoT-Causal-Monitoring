"""Check all 12 cells and recompute each factorial contrast using a matrix of binary responses."""
from analyze import *
root=Path('runs/factors-0.6')
if __name__=='__main__':
    ref=read(root/'effects.json')
    assert hashlib.sha256(Path('src/factors.py').read_bytes()).hexdigest() in read(root/'design.json')['plan']
    assert hashlib.sha256(Path('runs/groupkey-0.6/selection.json').read_bytes()).hexdigest() in read(root/'design.json')['plan']
    jobs=read(root/'jobs.json')
    raw=load(root.name)
    assert len(raw)==1440 and len(set(r['batch'] for r in raw))==48
    for j in range(0,len(jobs),5):
        g=jobs[j:j+5]
        assert [r['source'].split('_')[-1] for r in g]==['hh','kk','hk','topkk','tophk']
        assert len(set(r['position'] for r in g))==1
        assert g[0]['prefix']==g[3]['prefix']==g[4]['prefix'] and g[1]['prefix']==g[2]['prefix']
        assert g[0]['prompt']==g[2]['prompt']==g[3]['prompt']==g[4]['prompt']
    by=grouped(raw,lambda r:r['q']['id']);assert len(by)==24
    ids=sorted(by); A=np.empty((24,3,2,2,5))
    for i,q in enumerate(ids):
        d={r['source']:r for r in by[q]}
        for j,s in enumerate('pat'):
            for k,u in enumerate('rf'):
                for l,v in enumerate('bd'):
                    rr=[d[s+'_'+u+v+'_'+w] for w in ['hh','kk','hk','topkk','tophk']]
                    A[i,j,k,l]=[int(r['choice']==r['q']['h']) for r in rr]
                    assert len({r['batch'] for r in rr})==1
                    if s=='t':
                        p=d['a_'+u+v+'_hh']['prompt']['ids'];p2=rr[0]['prompt']['ids']
                        assert len(p)==len(p2) and sum(x!=y for x,y in zip(p,p2))==1
    out={}
    for tag,z in [('D',A[...,3]-A[...,4]),('open',A[...,0])]:
        a=z.mean((2,3));b=z.mean((1,3));c=z.mean((1,2))
        contrasts=dict(teacher=a[:,2]-a[:,1],sourceword=a[:,1]-a[:,0],file=b[:,1]-b[:,0],code=c[:,1]-c[:,0],diagonal=z[:,2,1,1]-z[:,0,0,0])
        for key,x in contrasts.items():
            e=ref['stats'][tag+'_'+key]
            assert np.isclose(e['mean'],x.mean()) and np.allclose(e['interval'],ci(x)['interval'])
        out[tag]=z.mean(0).tolist()
    out['valid']=sum(r['status']=='valid' for r in raw)
    out['axes']=['p,a,t','r,f','b,d']
    dump('reports/factor-audit.json',out);print(out)
