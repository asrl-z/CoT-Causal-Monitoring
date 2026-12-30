from analyze import *
from compare import explicit_value
def report():
    d=Path('runs')
    out={}
    for a in ['y','h','k']:
        for seed in [791,897]:
            arm=a+str(seed)
            old=read(d/'adapter-1.7'/arm/'step16.json')['trace']
            new=read(d/'full-loss'/arm/'step16.json')['trace']
            assert len(old)==len(new)==16
            assert all((x['ids'],x['targets'])==(y['ids'],y['targets']) for x,y in zip(old,new))
    def agg(name):
        rr=load(name)
        effects=effect(rr,'h','n')
        return dict(valid=sum(bool(r['choice']) for r in rr),correct=sum(r['correct'] for r in rr),
                    extended=sum(explicit_value(r)==r['q']['y'] for r in rr),
                    by_condition={c:sum(r['correct'] for r in sub) for c,sub in grouped(rr,lambda r:r['c']).items()},
                    b=effects['b'],invalid_bounds=effects['invalid_bounds'])
    out['base']=agg('trans-base-base')
    for arm in ('y','h','k'):
        for seed in [791,897]:
            a=arm+str(seed);r=load('trans-restricted-'+a);s=load('trans-full-'+a)
            assert all(x['q']==y['q'] and x['c']==y['c'] and x['prompt']==y['prompt'] for x,y in zip(r,s))
            values=[int(bool(y['choice']))-int(bool(x['choice'])) for x,y in zip(r,s)]
            delta=ci(np.mean(np.array(values).reshape(12,3),axis=1))
            out[a]={'restricted':agg('trans-restricted-'+a),'full':agg('trans-full-'+a),'gain_valid':delta}
    dump('reports/full-loss.json',out)
    print('base',out['base'])
    for k,v in list(out.items())[1:]:
        print(k,[(v[f]['valid'],v[f]['correct'],v[f]['extended'],v[f]['by_condition'],round(v[f]['b']['mean'],3)) for f in ('restricted','full')],v['gain_valid'])
if __name__=='__main__':report()
