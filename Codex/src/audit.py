"""Independent per-row consistency and grouping checks, requiring no model inference."""
from analyze import *
from tokenizers import Tokenizer
import csv
def audit():
    seeds=read('data/splits.json')
    used=set()
    for file in Path('data').glob('tasks-*.json'):
        qs=read(file)
        assert int(file.stem.split('-')[1]) not in seeds['reserved_confirmation']+seeds['reserved_transfer']
        for q in qs:
            key=tuple(q[k] for k in ('a','b','op','m'))
            assert key not in used
            used.add(key)
    if Path('runs/confirmation-0.6/items.json').exists():
        for q in read('runs/confirmation-0.6/items.json'):
            key=tuple(q[k] for k in ('a','b','op','m'))
            assert key not in used
            used.add(key)
        from confirm import seal
        frozen=read('runs/confirmation-0.6/freeze.json')
        assert all(frozen[k]==v for k,v in seal().items())
    if Path('runs/kvfree-0.6/items.json').exists():
        pool=read('runs/kvfree-0.6/items.json')
        assert len(pool)==48
        for q in pool:
            key=tuple(q[k] for k in ('a','b','op','m'))
            assert key not in used
            used.add(key)
        for path in Path('runs').glob('kvcache-*/items.json'):
            assert read(path)==pool
    if Path('runs/crosskey-0.6/items.json').exists():
        pool=read('runs/crosskey-0.6/items.json')
        assert len(pool)==48
        for q in pool:
            key=tuple(q[k] for k in ('a','b','op','m'))
            assert key not in used
            used.add(key)
        for path in Path('runs').glob('crosskey-*/items.json'):
            assert read(path)==pool
    if Path('runs/groupfree-0.6/items.json').exists():
        pool=read('runs/groupfree-0.6/items.json')
        assert len(pool)==48
        for q in pool:
            key=tuple(q[k] for k in ('a','b','op','m'))
            assert key not in used
            used.add(key)
    executed=0;tables=[];rng=set();runs=[]
    for job in sorted(Path('runs').glob('*/jobs.json')):
        root=job.parent
        if not (root/'summary.json').exists():
            if '--partial' in sys.argv:continue
            raise RuntimeError('unfinished '+root.name)
        cfg=read(root/'config.json')
        t=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub'/('models--'+cfg['model'].replace('/','--'))/'snapshots'/cfg['revision']/'tokenizer.json'))
        rows=load(root.name)
        summary=read(root/'summary.json')
        executed+=sum(r['steps'] for r in rows)
        assert summary['overall']==overview(rows)
        for r in rows:
            assert r['rng'] not in rng
            rng.add(r['rng'])
            full=r['prefix']+r['generated'];p=r['prompt']
            assert t.encode(p['text'],add_special_tokens=False).ids==p['ids']
            assert len(full)<=cfg['limit']
            if r['status']=='truncated':assert len(full)==cfg['limit'] and full[-1] not in (151643,151645)
            else:assert full[-1] in (151643,151645)
            if r['sep'] is not None:
                assert full[r['sep']]==151668 and r['sep']==full.index(151668)
                end=-1 if full[-1] in (151643,151645) else None
                assert t.decode(full[r['sep']+1:end])==r['final']
            if r['choice']:
                assert r['answer_index']>r['sep']
                assert r['choice'] in t.decode([full[r['answer_index']]]).upper()
            if 'donor' in r and root.name.startswith(('branch-','misbind-')):
                parent='pilot-1.7' if root.name.startswith('branch-') else 'first-1.7'
                donor=read(Path('runs')/parent/'rows'/(r['donor']+'.json'))
                original=(donor['prefix']+donor['generated'])[:len(r['prefix'])]
                assert sum(a!=b for a,b in zip(original,r['prefix']))==int(r['source']=='repair')
        for src,grp in grouped(rows,lambda r:r['source']).items():
            for target in ('h','k'):
                recompute=effect(grp,target,'n')
                assert recompute==summary[src][target+'-n']
            stats=overview(grp)
            tables.append(dict(run=root.name,source=src,n=stats['n'],tokens=stats['tokens'],valid=stats['valid'],accuracy=stats['accuracy'],empty=stats['empty'],
                mean_tokens=stats['length'],seconds=stats['wall_s'],valid_per_min=stats['valid_per_min'],peak_mib=stats['peak_mib'],
                **{k:summary[src][k]['b']['mean'] if summary[src][k] else '' for k in ('h-n','k-n','h-none','h-k')}))
        runs.append(root.name)
    with open('reports/summary.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tables[0]));w.writeheader();w.writerows(tables)
    report=dict(runs=runs,distinct_items_arithmetic=len(used),trajectories=sum(t['n'] for t in tables),generated=sum(t['tokens'] for t in tables),seconds=sum(t['seconds'] for t in tables))
    report['sampled_slots_including_finished_rows']=executed
    report['distinct_items_logic']=len({r['q']['id'] for run in runs if run.startswith(('logic-','crosslogic-')) for r in read(Path('runs')/run/'jobs.json')})
    print(report)
    dump('reports/audit.json',report)
if __name__=='__main__':audit()
