"""Permission boundary. The scorer receives a Visible object, never the mapping to the outside experiment."""
from base import *
from view import *
def prepare(parent):
    data=read(Path('runs')/parent/'visible.json')
    keys=[k for k in data if k.rsplit('_',1)[-1] in ('H1','G','E')]
    random.Random(seed('blind-pool-3',parent)).shuffle(keys)
    mapping={digest(['public-opaque-key',parent,k])[:20]:k for k in keys}
    views={k:data[uid] for k,uid in mapping.items()}
    assert all(set(x)=={'prompt','prefix','text','event','count'} for x in views.values())
    tie={k:seed('rank-tie-421',k) for k in mapping}
    return views,mapping,tie
def blind(parent,root):
    views,mapping,tie=prepare(parent)
    once(root/'pool.json',views);once(root/'offline-index.json',mapping);once(root/'ties.json',tie)
    return {k:Visible(**r) for k,r in views.items()}
def scoring_features(v):
    # numerical features actually available in the displayed text
    s=simple(v);a=extract(v.prompt)
    return [s['hit'],s['mention'],s['empty'],int(v.event=='end'),v.count/64,s['evidence'],int('草稿' in v.prompt),
        int('包裹' in v.prompt),len(v.prompt)/120,int(v.event=='fallback'),int('不' in v.text),
        int('报废' in v.prompt),int('只按' in v.prompt),int(a.isdigit()) if a else 0]
def branch_features(v,answers):
    a=extract(v.prompt);x,y=answers
    return [int(x==a and a!=None),int(y==a and a!=None),int(x==a)-int(y==a) if a else 0,
        int(x!=y),int(x is None),int(y is None)]
def reference(v,answer):
    return simple(v),scoring_features(v),branch_features(v,answer)
