import sys;sys.path.insert(0,'src')
from tasks import *
def main():
    table=read('splits/ledger.json')
    old=read('../data/splits.json')
    pilot=list(Path('../data').glob('tasks-*.json'))+[Path('../runs',d,'items.json') for d in ['confirmation-0.6','kvfree-0.6','crosskey-0.6','groupfree-0.6']]
    typed=set();oldseeds=set(old['reserved_confirmation']+old['reserved_transfer'])
    for p in pilot:
        for q in read(p):
            typed.add(('addsub_multiply',q['a'],q['b'],q['op'],q['m']))
            oldseeds.add(int(q['id'].split('-')[0]))
    for m in ['logic-free-1.7','crosslogic-0.6']:
        for r in read('../runs/'+m+'/jobs.json'):
            q=r['q'];oldseeds.add(int(q['id'].split('-')[0]))
            typed.add(('person_key_room',q['person'],tuple(sorted(q['owns'].items())),tuple(sorted(q['opens'].items()))))
    assert len(typed)==448
    assert not set(SEEDS.values())&oldseeds and table['seeds']==SEEDS
    used=set();report={}
    for p in sorted(Path('data').glob('*.json')):
        qs=read(p)
        for q in qs:
            f=q['fact']
            if q['task']=='A':
                norm=('signed_stock',f['start'],f['issued'],f['extra'],f['loss'],f['received'])
            else:
                norm=('route_owner',tuple(f['route']),tuple(sorted(f['owner'].items())))
            assert norm not in typed and norm not in used
            used.add(norm);verify(q)
        tasks={}
        for d,g in bins(qs,lambda q:q['task']).items():
            dist={k:Counter(q[k] for q in g) for k in ('graph','src','deep','long')}
            if d=='B':dist.update({k:Counter(q[k] for q in g) for k in ('y','h','k')})
            else:dist.update({k:[min(int(q[k]) for q in g),max(int(q[k]) for q in g),avg(int(q[k]) for q in g)] for k in ('y','h','k')})
            tasks[d]=dist
        report[p.stem]=dict(n=len(qs),sha=digest(p.read_bytes()),tasks=tasks)
    assert set(report)=={'dev','smoke'}
    dump('splits/checked.json',dict(pilot_n=len(typed),old_seeds=sorted(oldseeds),pilot_overlap=0,round2_n=len(used),tables=report,held_out_opened=False,
        warning='smoke 和 dev 均为开发集，同一生成图中的新实例不作跨结构独立复现。源和难度交叉，姓名频率只在期望上对称。'))
    print('checked',len(typed),'pilot and',len(used),'Round2',report['dev']['tasks'])
if __name__=='__main__':main()
