"""Predict a target-specific binary event on both letter directions from the earlier k-only experiment."""
from analyze import *
def design(tag,cue,model):
    return [1]+([tag] if model in ['tag','add','cross'] else [])+([cue] if model in ['cue','add','cross'] else [])+([tag*cue] if model=='cross' else [])
def compare(size):
    train=[r for r in load('binding-'+size) if r['source'] in ('tag','sham') and r['c'] in ('n','k')]
    fresh=load('match-'+size)
    results={};losses={}
    for name in ['mean','tag','cue','add','cross']:
        X=[design(r['source']=='tag',r['c']=='k',name) for r in train]
        y=[r['choice']==r['q']['k'] for r in train]
        coef=np.linalg.lstsq(X,y,rcond=None)[0]
        losses[name]={}
        for key,group in grouped(fresh,lambda r:r['q']['id']).items():
            vals=[]
            for target in ('h','k'):
                for r in group:
                    tag=r['source'][-1]
                    if tag not in ('n',target) or r['c'] not in ('n',target):continue
                    pred=np.clip(np.dot(coef,design(tag==target,r['c']==target,name)),0.,1.)
                    vals.append((pred-float(r['choice']==r['q'][target]))**2)
            assert len(vals)==8
            losses[name][key]=avg(vals)
        results[name]=dict(coef=coef.tolist(),brier=avg(losses[name].values()))
    results['cross_minus_add']=ci(losses['cross'][k]-losses['add'][k] for k in losses['add'])
    dump('reports/predict-'+size+'.json',dict(results=results,losses=losses));print(size,results)
if __name__=='__main__':
    for size in ('0.6','1.7'):compare(size)
