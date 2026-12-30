from analyze import *
from tokenizers import Tokenizer
root=Path('runs/groupfree-0.6')
if __name__=='__main__':
    design=read(root/'design.json')['plan'];ref=read(root/'effects.json')
    for p in [Path('src/groupfree.py'),Path('runs/groupkey-0.6/selection.json')]:
        assert hashlib.sha256(p.read_bytes()).hexdigest() in design
    order=read(root/'jobs.json')
    rev=read(root/'manifest.json')['revision']
    t=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots'/rev/'tokenizer.json'))
    expected=['hh','kk','hk','self_hh']+[w+'_'+c for w in ['all','top','rest','control'] for c in ['kk','hk']]
    assert len(order)==1152
    for off in range(0,1152,24):
        g=order[off:off+24]
        assert len({r['q']['id'] for r in g})==1
        assert [r['source'] for r in g]==[s+'_'+c for s in ['math','code'] for c in expected]
        for r in g:
            q=r['q']
            assert f"对应选项 {q['y']}。" in t.decode(r['prefix'])
            assert r['position']==len(r['prompt']['ids'])+len(r['prefix'])-2
            assert t.decode([r['prefix'][-2]]).strip()==q['k' if r['source'].split('_',1)[1] in ['kk','hk'] else 'h']
    raw=load(root.name)
    groups=grouped(raw,lambda r:r['q']['id'])
    assert len(groups)==48
    assert Counter(r[0]['shift'] for r in groups.values())==Counter({i:8 for i in [1,2,3,5,6,7]})
    items={}
    for q,rr in groups.items():
        assert len({r['batch'] for r in rr})==1
        by={r['source']:r for r in rr}
        items[q]={}
        for scene in ['math','code']:
            vals={}
            for arm in expected:
                j=by[scene+'_'+arm]
                vals[arm]=int(j['choice']==j['q']['h'])
                if j['donor']:
                    o=by[scene+'_hh']
                    assert j['prompt']==o['prompt'] and j['prefix']==o['prefix']
            delta=vals['top_kk']+vals['control_hk']-vals['control_kk']-vals['top_hk']
            assert delta==ref['items'][q][scene+'_advantage']
            items[q][scene]=delta
    for scene in ['math','code']:
        assert ci(d[scene] for d in items.values())==ref['stats'][scene+'_advantage']
    for src,rows in grouped(raw,lambda r:r['source']).items():
        assert len(rows)==48
        for k in 'hky':assert sum(r['choice']==r['q'][k] for r in rows)==ref['cells'][src][k]
    dump('reports/groupfree-audit.json',items)
    print('checked 48 paired problems, 1152 trajectories, two settings, grouped donors, matching positions and contrasts')
