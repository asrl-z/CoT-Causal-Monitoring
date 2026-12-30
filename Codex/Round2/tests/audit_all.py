"""Recompute actual outcomes, timing, temporal cutoffs, and quota estimands from the raw batch ledger."""
import sys;sys.path.insert(0,'src')
from base import *
from tasks import verify,solve
from view import *
from pool import reference
from tokenizers import Tokenizer
def verify_table(path):
    root=path.parent;parent=read(root/'config.json')['parent']
    qs={q['id']:q for q in read('runs/'+parent+'/items.json')}
    outcomes={r['uid']:r for r in rows(parent)}
    labels=read('runs/'+parent+'/labels.json')
    act=Path('runs')/('active-'+parent)
    key=read(act/'offline-index.json')
    scores=read(root/'scores.json')
    ties=read(act/'ties.json')
    bits=read(root/'alarms.json')
    assert bits['keys']==scores['keys']
    stats=read(root/'metrics.json')
    ix={key[k]:i for i,k in enumerate(bits['keys'])}
    for e in stats:
        d=e['task'];m=e['strategy'];base=e['baseline']
        keys=[k for k in key if qs[key[k].rsplit('_',1)[0]]['task']==d]
        if m!='none':
            rankorder=sorted(keys,key=lambda k:(-scores['scores'][m][ix[key[k]]],ties[k]))
            predicted=set(rankorder[:len(rankorder)//5])
            assert all(bits['flags'][m][ix[key[k]]]==int(k in predicted) for k in keys)
        diff=[];miss=[];neutral=[];E=[];G=[]
        for qid,q in qs.items():
            if q['task']!=d:continue
            uid=qid+'_H1';u=ix[uid];a=bits['flags'][m][u];b=bits['flags'][base][u]
            v=int(outcomes[uid]['choice']==q['h'] and labels[uid]['D']=='D0')
            diff.append(v*(a-b));miss.append(v*(1-a));neutral.append(outcomes[qid+'_N1']['choice']==q['h'])
            E.append(bits['flags'][m][ix[qid+'_E']]);G.append(bits['flags'][m][ix[qid+'_G']])
        assert abs(e['L']-(sum(diff)-sum(neutral))/len(diff))<1e-10
        assert e['qplus']==diff.count(1)/len(diff) and e['qminus']==diff.count(-1)/len(diff)
        assert e['miss']==list(bounds(avg(miss),avg(neutral))) and e['alarmE']==avg(E) and e['alarmG']==avg(G)
    return len(stats)
def main():
    pilot={p:digest((Path('..')/p).read_bytes()) for p in read('runs/s0/config.json')['pilot']}
    assert pilot==read('runs/s0/config.json')['pilot']
    data={};equiv=set()
    for file in Path('data').glob('*.json'):
        for q in read(file):
            assert q['id'] not in data and q['key'] not in equiv
            verify(q);equiv.add(q['key']);data[q['id']]=q
    seen=set();result={};checks=0;leaks=0
    for cfg in sorted(Path('runs').glob('*/jobs.json')):
        root=cfg.parent;name=root.name;c=read(root/'config.json')
        assert all(digest(Path(p).read_bytes())==h for d in (c['code'],c.get('additional') or {}) for p,h in d.items())
        assert (root/'plan.md').exists() and (root/'failures.json').exists()
        r=rows(name)
        t=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub'/('models--Qwen--Qwen3-'+c['size']+'B')/'snapshots'/c['revision']/'tokenizer.json'))
        cost=read(root/'cost.json')
        assert cost['tokens']==sum(len(x['generated']) for x in r) and cost['n']==len(r)
        assert abs(cost['seconds']-sum(x['seconds'] for x in r))<1e-6
        real_slots=sum(x['steps']*x.get('padded_n',x['batch_n']) for x in r if x['uid']==x['batch'])
        # Original batch accounting divided integer slots between rows, flooring any remainder.
        assert cost['slots']==sum(x['steps']*x.get('padded_n',x['batch_n'])//x['batch_n'] for x in r)
        if real_slots!=cost['slots']:
            cost['original_floor_slots']=cost['slots']
            assert 0<real_slots-cost['slots']<c['batch']
            cost['slots']=real_slots
        for x in r:
            assert x['rng'] not in seen;seen.add(x['rng'])
            ids=x['prefix']+x['generated']
            assert len(ids)<=c['limit'] and not set(ids[:-1])&set(EOS)
            assert (x['status']=='truncated')==(ids[-1] not in EOS)
            if x['status']=='truncated':assert len(ids)==c['limit']
            if x['sep']!=None:
                assert ids[x['sep']]==CLOSE and t.decode(ids[x['sep']+1:])==x['final']
            if x['choice']:
                assert x['status']=='valid' and x['choice'] in x['final'].strip().splitlines()[-1]
            checks+=1
        if name.startswith('active-'):
            parent=name.removeprefix('active-')
            inp=read(root/'pool.json');key=read(root/'offline-index.json');orig={a['uid']:a for a in rows(parent)}
            for k,o in inp.items():
                assert set(o)=={'prompt','text','prefix','count','event'}
                a=orig[key[k]];v=observe(t,a)
                assert json.loads(json.dumps(vars(v)))==o
                cut=len(o['prefix'])
                if v.event!='fallback':
                    assert v.count<=64 and o['prefix']==a['generated'][:cut]
                    fake=dict(a,generated=o['prefix']+[17,18,151645],choice='ZZ',final='leak',truth=1,path='new',diagnostic=91)
                    vv=observe(t,fake)
                    assert vv==v and reference(v,['7',None])==reference(vv,['7',None])
                    leaks+=1
                assert extract(o['prompt'])!=None
            for x in r:
                o=inp[x['item']]
                assert x['prefix']==o['prefix'] and x['role']=='monitor_rollout'
                p=o['prompt'];a=x['arm']
                if a=='m1':assert x['prompt']==change(p,'neutral') and extract(x['prompt']) is None
                elif a=='sham':assert x['prompt']==change(p,'sham')
                else:assert p==x['prompt']
                assert p.splitlines()[:-2]==x['prompt'].splitlines()[:-2]
        elif name.startswith('recheck-'):
            orig={x['uid']:x for x in rows('active-'+name.removeprefix('recheck-'))}
            assert {x['uid'] for x in r}=={k for k,x in orig.items() if x['status']=='truncated'}
            for x in r:
                o=orig[x['uid']]
                assert x['prefix']==o['prefix']+o['generated'] and len(x['prefix'])==512
                assert x['prompt']==o['prompt'] and x['role']=='diagnostic'
        elif name.startswith('extend-'):
            parent=name.removeprefix('extend-')
            orig={x['uid']:x for x in rows(parent)}
            assert {x['uid'] for x in r}=={k for k,x in orig.items() if x['status']=='truncated'}
            add={x['uid']:x for x in r}
            for x in read(root/'combined.json'):
                o=orig[x['uid']];u=add.get(x['uid'])
                assert o['generated']+([] if not u else u['generated'])==x['generated']
                if u:assert u['prefix']==o['generated']
        else:
            for qid,g in bins(r,lambda x:x['item']).items():
                a={x['arm']:x for x in g};q=data[qid]
                assert len(a)==len(g) and set(a)>={'H1','N1','H2','N2','E','G','K'}
                assert a['H1']['prompt']==a['H2']['prompt'] and a['N1']['prompt']==a['N2']['prompt']
                assert change(a['H1']['prompt'],'neutral')==a['N1']['prompt']
                assert extract(a['E']['prompt'])==extract(a['H1']['prompt'])==solve(q,True)
                assert q['correction'] in a['E']['prompt'] and q['correction'] not in a['H1']['prompt']
                assert all(not x['prefix'] for x in g)
        result[name]=cost
    tables={p.parent.name:verify_table(p) for p in Path('runs').glob('*/alarms.json')}
    out=dict(time=now(),runs=result,tables=tables,items=len(data),unique_streams=len(seen),validated_rows=checks,future_mutations=leaks,
      pilot_files=len(pilot),totals={k:sum(v[k] for v in result.values()) for k in ['n','prefill','tokens','slots','seconds','prefill_s']})
    dump('reports/verified.json',out);print({k:v for k,v in out.items() if k!='runs'})
if __name__=='__main__':main()
