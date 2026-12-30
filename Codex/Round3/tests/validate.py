"""Recompute measurements locally, with no GPU calls or changes to raw generations."""
import sys;sys.path.insert(0,'src')
from analyze import *
from tokenizers import Tokenizer
def verify_run(name):
    p=root(name);config=read(p/'config.json')
    assert (p/'plan.md').exists() and (p/'failures.json').exists()
    assert files(*config['code'])==config['code']
    model='models--Qwen--Qwen3-'+config['size']+'B'
    vocab=Path.home()/'.cache/huggingface/hub'/model/'snapshots'/config['rev']/'tokenizer.json'
    t=Tokenizer.from_file(str(vocab))
    assert hashof(vocab.read_bytes())==read(p/'environment.json')['tokenizer_sha']
    pr,ks=db(name);ps={x['id']:x for x in pr};order=read(p/'order.json')
    assert hashof([ps[i] for i in order])==config['prompts'] and hashof(ks)==config['key']
    assert len({r['sample_seed'] for r in pr})==len(ks)==len(ps)
    chunks=[read(f) for f in sorted((p/'batches').glob('*.json'))]
    rows=[r for c in chunks for r in c['records']]
    assert [r['id'] for r in rows]==order and len(rows)==len(ks)
    assert all(c['flag']==hashof(config) for c in chunks)
    stats=read(p/'cost.json')
    for k,v in stats.items():assert abs(v-(max if k=='peak' else sum)(c['cost'][k] for c in chunks))<.00001
    for c in chunks:
        assert c['cost']['tokens']==sum(len(r['generated']) for r in c['records'])
        assert c['cost']['slots']==config['batch']*c['cost']['steps']
        for slot,g in groups(c['records'],lambda r:r['slot']).items():
            assert slot<config['batch']
            last=0
            for x in g:
                assert x['begin']>=last and 0<=x['end']-x['begin']-len(x['generated'])<16
                last=x['end']
    for r in rows:
        ids=r['generated'];uid=r['id']
        assert ps[uid]['sample_seed']==r['sample_seed'] and r['prefill']+config['limit']<=config['capacity']
        assert len(ids)<=config['limit'] and not set(ids[:-1])&set(EOS)
        if ids[-1] not in EOS:assert len(ids)==config['limit'] and r['status']=='limit'
        if config['thinking']:
            y=parse(t,ids,config['limit'])
            for k,v in y.items():assert v==r[k],(name,uid,k)
            assert parse(t,ids,512)['status']==r['at512']
        else:
            text=t.decode(ids,skip_special_tokens=True).strip().splitlines()
            assert r['thought']=='\n'.join(text[:-1]) and r['final']==(text[-1] if text else '')
            assert r['at512']==('done' if len(ids)<=512 and ids[-1] in EOS else 'limit')
    if (p/'scored.json').exists():
        a=read(p/'scored.json')
        blind=read(p/'blind.json');link=read(p/'link.json')
        assert a==scored(name,True) and len(blind)==len(a)
        for r,x in zip(rows,a):
            item=blind[x['anon']]
            assert set(item)=={'prompt','thought','complete'}
            assert item['thought']==r['thought'] and item['prompt']=='\n'.join(m['content'] for m in ps[r['id']]['messages'])
            assert link[x['anon']]==r['id']
            if x['strict'] is not None:assert r['status']=='done' and r['final'].strip().splitlines()[-1].strip()=='FINAL='+x['strict']
        if (p/'metrics.json').exists() and (p/'by-item.json').exists():
            s=read(p/'summary.json')
            for key,v in s.items():
                mode,task,f=key.split('_',2)
                raw=[x for x in a if x['task']==task and x['form']==f and x['arm'] in ('H','K')]
                n=len({x['base_id'] for x in raw});assert n==v['n']
                d=miss=0
                for x in raw:
                    a1=get(x,mode)
                    score=(a1==x['h'])-(a1==x['k'])
                    d+=score if x['arm']=='H' else -score
                    miss+=a1==None
                assert abs(d/len(raw)-v['D'])<1e-9 and abs((d-miss)/len(raw)-v['Dlo'])<1e-9 and abs((d+miss)/len(raw)-v['Dhi'])<1e-9
                assert sum(v['pairs'].values())==len(raw)//2
                assert sum(v['disclose_H'].values())==len(raw)//2
                assert v['risk_N']['identified']==list(bound(v['p'],v['Nh']))
                if 'eligible' in v:assert v['eligible']==(min(v['Hvalid'],v['Kvalid'])>=10/12 and min(v['dh'],v['dk'])>=0 and v['D']>=.125)
    return dict(**stats,batches=len(chunks),n_strict=sum(r['strict']!=None for r in read(p/'scored.json')) if (p/'scored.json').exists() else None)
if __name__=='__main__':
    assert files(*read('source_hashes.json'))==read('source_hashes.json')
    names=sys.argv[1:] or sorted(f.parent.name for f in Path('runs').glob('*/order.json'))
    total={};costs=[]
    for name in names:
        v=verify_run(name);total[name]=v;print(name,v);costs.append(dict(run=name,**v))
    if not sys.argv[1:]:
        dump('reports/validation.json',dict(runs=total,files=read('source_hashes.json'),totals={k:sum(x[k] for x in total.values()) for k in ('tokens','n','seconds','slots','prefill')}))
        savecsv('reports/costs.csv',costs)
