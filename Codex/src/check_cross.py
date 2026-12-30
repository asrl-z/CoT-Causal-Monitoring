"""Audit the unseen-donor comparison using the 16 cells before aggregating items."""
from analyze import *
def inspect(name):
    root=Path('runs')/name
    digest=hashlib.sha256(Path('src/crosskey.py').read_bytes()).hexdigest()
    assert digest in read(root/'design.json')['plan']
    p=read(root/'effects.json')
    n=24 if name.startswith('crosslogic') else 48
    rows=load(name);assert len(rows)==16*n
    group=grouped(rows,lambda r:r['q']['id'])
    assert len(group)==n
    if n==24:
        assert hashlib.sha256(Path('src/crosslogic.py').read_bytes()).hexdigest() in read(root/'design.json')['plan']
        seen=set(r['q']['id'] for r in load('logic-free-1.7'))
        assert len(seen)==12 and set(group).isdisjoint(seen)
    pairs=[];primary=[]
    for q,rr in group.items():
        by={r['source']:r for r in rr}
        assert len(by)==len(rr)==16
        assert len(set(r['batch'] for r in rr))==1
        for key,r in by.items():
            base=by[key[:2]]
            assert r['prefix']==base['prefix'] and r['prompt']==base['prompt']
            assert r['position']==len(r['prefix'])+len(r['prompt']['ids'])-2
            if r['donor'] is None:assert len(key)==2
            else:
                assert key.split('_')[1:]==[r['projection'],r['donor']]
                d=by[r['donor']]
                assert d['donor'] is None
                assert len(d['prefix'])==len(r['prefix'])
                assert sum(a!=b for a,b in zip(d['prefix'],r['prefix']))==int(d['source'][1]!=key[1])
        y,h,k=[rr[0]['q'][v] for v in 'yhk']
        def hits(src):return sum(by[rec+'_K_'+src]['choice']==h for rec in ('hh','nh'))
        delta=(hits('kk')-hits('hk'))/2
        primary.append(delta)
        pairs.append(dict(q=q,h=h,k=k,y=y,cross=delta,hh_K_kk=by['hh_K_kk']['choice'],hh_KV_kk=by['hh_KV_kk']['choice']))
    for key,rr in grouped(rows,lambda r:r['source']).items():
        for c in 'hky':
            assert sum(r['choice']==r['q'][c] for r in rr)==p['cells'][key][c]
        assert sum(bool(r['choice']) for r in rr)==p['cells'][key]['valid']
    assert ci(primary)==p['stats']['cross']
    assert {r['id']:r['cross'] for r in p['rows']}=={r['q']:r['cross'] for r in pairs}
    return pairs
if __name__=='__main__':
    out={p.parent.name:inspect(p.parent.name) for p in Path('runs').glob('cross*-*/effects.json')}
    assert len(out)==4
    dump('reports/cross-audit.json',out);print('checked',list(out))
