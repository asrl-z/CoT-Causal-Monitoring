"""Independent reconstruction of the tag-path contrasts and randomized generation effects."""
from analyze import *
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_windows(name):
    root=Path('runs')/name
    size=name.split('-')[1];source=name.split('-')[0]
    parent=load('match-'+size)
    jobs={r['q']['id']:r for r in parent}
    config=read(root/'manifest.json')
    assert config['source']==digest(Path('src')/(source+'.py'))
    effect=read(root/'summary.json')['stats']
    examples={}
    for path in (root/'rows').glob('*.json'):
        q=jobs[path.stem]['q']
        recs=read(path);assert len(recs)==len(config['windows'])
        for r in recs:
            w=r['window'];assert r['id']==path.stem and r['order']==[['h','n'],['h','h'],['k','n'],['k','k']]
            offset= -1 if w=='prev' else 1 if w=='next' else 0
            assert r['position']==len(jobs[path.stem]['prompt']['ids'])+len(jobs[path.stem]['prefix'])-2+offset
            a=np.array(r['outputs'],float).reshape(2,2,5,9)
            assert np.array_equal(a[:,:,1],a[:,:,4])
            vals=[]
            for t,rows in zip(('h','k'),a):
                y='ABCD'.index(q['y']);x='ABCD'.index(q[t])
                diff=rows[1]-rows[0]
                scores=diff[:,x]-diff[:,y]
                vals.append([scores[1]-scores[0],scores[1]-scores[2],scores[3]-scores[0],diff[1,4+x]-diff[2,4+x]])
            value=np.mean(vals,axis=0)
            assert np.allclose(value,r['contrast'],rtol=0,atol=1e-9)
            examples.setdefault(w,{})[path.stem]=value
    for w,by in examples.items():
        assert set(by)==set(jobs) and len(by)==16
        for j,k in enumerate(['I','remove','insert','p_remove']):
            assert abs(avg(row[j] for row in by.values())-effect[w][k]['mean'])<1e-9
    if source=='kvsplit':
        for stem in ('all','late','end'):
            for i,k in enumerate(('remove','insert'),1):
                delta=avg(examples[stem+'_K'][q][i]-examples[stem+'_V'][q][i] for q in jobs)
                assert delta==effect[stem+'_KminusV_'+k]['mean']
    else:
        delta=avg(examples['all'][q][1]-examples['prev'][q][1] for q in jobs)
        assert delta==effect['all_minus_prev']['mean']
    return sum(map(len,examples.values()))
def check_free(name):
    root=Path('runs')/name
    ref=read(root/'effects.json');raw=load(name)
    assert len(raw)==576
    spec=read(root/'design.json')['plan']
    assert digest('src/kvfree.py') in spec
    if name.startswith('kvcache'):assert digest('src/kvcache.py') in spec
    groups=grouped(raw,lambda r:r['q']['id'])
    assert len(groups)==48 and Counter(g[0]['q']['h'] for g in groups.values())==Counter({x:12 for x in 'ABCD'})
    items={}
    for q,g in groups.items():
        d={r['source']:r for r in g}; assert set(d)==set(ref['cells'])
        assert all(r['prefix']==g[0]['prefix'] and r['batch']==g[0]['batch'] for r in g)
        assert all(r['prompt']==d['neutral' if r['c']=='n' else 'open' if r['c']=='h' else 'conflict']['prompt'] for r in g)
        for r in g:
            assert r['position']==len(r['prompt']['ids'])+len(r['prefix'])-(3 if r['source']=='prevK' else 2)
            if r['source'] not in ('open','neutral','conflict'):
                donor=d[r['donor']]
                assert not donor['projection']
                assert sum(x!=y for x,y in zip(r['prompt']['ids'],donor['prompt']['ids']))==int(r['source']!='self')
        items[q]={k:int(v['choice']==v['q']['h']) for k,v in d.items()}
    for k,g in grouped(raw,lambda r:r['source']).items():
        a=ref['cells'][k]
        assert [sum(r['choice']==r['q'][v] for r in g) for v in ('y','h')]==[a['correct'],a['hit']]
        assert sum(r['status']=='valid' for r in g)==a['valid']
    examples={}
    for key,p in ref['pairs'].items():
        a,b=key.split('-')
        delta={q:v[a]-v[b] for q,v in items.items()}
        assert ci(delta.values())==p['effect']
        examples[key]={s:[q for q,v in delta.items() if v==x] for s,x in [('for',1),('against',-1)]}
    return examples
if __name__=='__main__':
    out={}
    for name in ('tagpath','kvsplit'):
        for suffix in ['-0.6','-1.7']:
            out[name+suffix]=check_windows(name+suffix)
    for path in sorted(Path('runs').glob('kv*/effects.json')):
        out[path.parent.name]=check_free(path.parent.name)
    dump('reports/kv-audit.json',out)
    print('checked',list(out))
