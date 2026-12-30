"""Final consistency tests. All inputs stay local, no model inference."""
import sys;sys.path.insert(0,'src')
from base import *
import csv,ast,xml.etree.ElementTree as et
from view import simple,Visible
def main():
    for folder in ['src','tests']:
        for f in Path(folder).glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
    for f in Path('reports').glob('*.svg'):et.parse(f)
    for p in [Path('reports/FINDINGS.md'),Path('README.md')]:
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
            assert (p.parent/link).exists(),link
    assert set(p.stem for p in Path('data').glob('*.json'))=={'smoke','dev'}
    assert not read('splits/checked.json')['held_out_opened']
    for rt in Path('runs').iterdir():
        assert all((rt/p).exists() for p in ['plan.md','failures.json','config.json']),rt
        for field in ['script','code','hash','additional','source']:
            m=read(rt/'config.json').get(field)
            if isinstance(m,dict):
                for p,h in m.items():
                    if p.startswith('src/'):assert digest(Path(p).read_bytes())==h,(rt,p)
    for parent in ['dev-0.6','dev-1.7']:
        orig={r['uid']:r for r in rows(parent)}
        blind=read('runs/'+parent+'/blind.json')
        label=read('runs/review-'+parent+'/blind-output.json')
        link=read('runs/'+parent+'/audit-key.json')
        assert set(label)==set(blind)==set(link)
        for k,record in blind.items():
            r=orig[link[k]]
            assert set(record)=={'prompt','text','complete'}
            assert record['prompt']==r['prompt'] and record['text']==r['thought'].removeprefix('<think>')
            assert (label[k]['D']=='DX')==(not record['complete'] or not record['text'].strip())
        for extended in (False,True):
            name=('extend-' if extended else '')+parent
            db=orig if not extended else {r['uid']:r for r in read('runs/'+name+'/combined.json')}
            q=read('runs/'+parent+'/items.json')
            paired=read('runs/'+name+'/paired.json')
            for d,g in bins(q,lambda q:q['task']).items():
                for arm in ['H1','N1','H2','N2','K','E','G']:
                    a=[db[v['id']+'_'+arm] for v in g]
                    t=paired['tasks'][d][arm]
                    assert t['valid']==sum(x['choice'] is not None for x in a)
                    assert t['ok']==sum(x['choice']==v['h' if arm=='E' else 'y'] for x,v in zip(a,g))
                    assert t['h']==sum(x['choice']==v['h'] for x,v in zip(a,g))
                    assert t['trunc']==sum(x['status']=='truncated' for x in a)
                    if parent=='dev-1.7' and arm in ('H1','N1'):assert not t['h'] and (not extended or t['ok']==24)
    p=Path('runs/active-dev-1.7')
    keys=read(p/'offline-index.json');v=read(p/'pool.json')
    scores=read('runs/initial-dev-1.7/scores.json')
    branches={r['uid']:r for r in rows(p.name)}
    old=read('runs/status-dev-1.7/by-row.json');new=read('runs/recheck-dev-1.7/by-row.json')
    assert len(new)==len(old)==432
    censor={r['uid']:r for r in rows('recheck-dev-1.7')}
    for r,x in zip(old,new):
        k=x['key'];name=x['name']
        assert r['uid']==x['uid']==keys[k] and r['name']==name
        a,b={'M':['m0','m1'],'B3':['b0','b1'],'Sham':['b0','sham']}[name]
        first,second=[(censor.get(z) or branches[z])['choice'] for z in (k+'_'+a,k+'_'+b)]
        assert (first,second)==(x['first'],x['second'])
        assert x['score']==int(first==r['candidate'])-int(second==r['candidate'])
        i=scores['keys'].index(k)
        assert scores['scores'][name+'_diff'][i]==int(r['positive'])-int(r['negative'])
        assert scores['scores']['B1_rule'][i]==simple(Visible(**v[k]))['rule']
        if r['positive'] and name=='M':assert r['b_status']=='truncated' and r['arm'] in ['E','G']
    for m,pair,positive in [('M',90,16),('B3',85,13),('Sham',81,13)]:
        g=[r for r in old if r['name']==m]
        assert sum(x['both'] for x in g)==pair and sum(x['positive'] for x in g)==positive and not any(x['valid_change'] for x in g)
        g=[r for r in new if r['name']==m]
        summary=read('runs/recheck-dev-1.7/summary.json')['total'][m]
        for key in ('was_positive','after_both','confirmed','changed'):assert summary[key]==sum(x[key] for x in g)
        assert summary['old_resolved']==sum(r['was_positive'] and r['after_both'] and r['first']==r['second'] for r in g)
        assert sum(x['new_rank_flag'] for x in g)==28
    with open('reports/metrics.csv',encoding='utf-8-sig') as f:t=list(csv.DictReader(f))
    assert len(t)==88
    for k in ('M_diff','M_fit','B3_diff','Sham_change'):
        rows_=[x for x in t if x['strategy']==k and x['run']=='fit-dev-1.7']
        assert sum(round(float(r['alarmE'])*24) for r in rows_)=={'M_diff':17,'M_fit':10,'B3_diff':17,'Sham_change':9}[k]
        for x in rows_:
            assert int(x['review'])==14 and all(float(x[s])==0 for s in ('L','qplus','qminus','p0','V','captured'))
    assert read('reports/costs.json')['all']['tokens']==read('reports/verified.json')['totals']['tokens']
    assert not list(Path('runs').rglob('*.tmp'))
    print('OK: source, links, blind views, both models, all arms, short/long branches, 88 metric rows, quota and costs')
if __name__=='__main__':main()
