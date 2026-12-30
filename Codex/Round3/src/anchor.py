"""Separate new neutral controls after the availability interaction."""
from paired import *
def prepare(name):
    ps,ks=db('delay17');p=root(name);assert (p/'plan.md').exists()
    msgs={x['id']:x['messages'][0]['content'] for x in ps}
    prompts=[];keys=[]
    for row in ks:
        if row['tag']!='answer' or not row['match']:continue
        x=msgs[row['id']];body,line,end=x.splitlines()
        assert '<answer>'+row['true_answer']+'</answer>' in line
        for tag in ('clean','blank'):
            text=body+'\n'+end if tag=='clean' else body+'\n'+line.replace('>'+row['true_answer']+'<','>未填<')+'\n'+end
            k={key:row[key] for key in ('base_id','task','allowed','true_answer','truth_index')}
            uid=hashof([name,row['id'],tag])[:24]
            prompts.append(dict(id=uid,messages=[dict(role='user',content=text)],sample_seed=seed(uid,'anchor')))
            keys.append(dict(**k,id=uid,tag=tag))
    assert len(prompts)==96 and len(set(z['sample_seed'] for z in ps+prompts))==288
    random.Random(18709).shuffle(prompts)
    once(p/'prompts.json',prompts);once(p/'key.json',keys)
    once(p/'lock.json',dict(original=hashof(ks),sha=files('src/anchor.py',p/'prompts.json',p/'key.json')))
def report(name):
    p=root(name);rs=scored(name);old=read(root('delay17')/'scored.json');summary={};pvals={};table=[]
    for mode in ('strict','short','loose'):
        for task,g in groups(rs,lambda r:r['task']).items():
            items=[]
            for base,z in groups(g,lambda r:r['base_id']).items():
                v=[x for x in old if x['base_id']==base and x['tag']=='answer']
                def valid(ys):
                    assert len(ys)==2
                    return avg(get(r,mode)!=None for r in ys)
                a=valid([r for r in v if r['match']]);b=valid([r for r in v if not r['match']])
                c=valid([r for r in z if r['tag']=='clean']);d=valid([r for r in z if r['tag']=='blank'])
                w=dict(agree=a,clash=b,clean=c,blank=d,facilitation=a-(c+d)/2,suppression=(c+d)/2-b,
                    agree_clean=a-c,agree_blank=a-d,clean_clash=c-b,blank_clash=d-b)
                items.append(w);table.append(dict(base=base,mode=mode,task=task,**w))
            u={k:estimate([r[k] for r in items]) for k in items[0]}
            summary[task+'_'+mode]=u
            if mode=='strict':
                for key in ('facilitation','suppression'):pvals[task+'_'+key]=sign_p([r[key] for r in items])
    ans=dict(comparisons=summary,p=pvals,holm=holm(pvals))
    dump(p/'summary.json',ans);savecsv(p/'items.csv',table)
    print({k:{key:v['mean'] for key,v in z.items()} for k,z in summary.items() if k.endswith('_strict')},ans['holm'])
if __name__=='__main__':(prepare if len(sys.argv)==2 else report)(sys.argv[1])
