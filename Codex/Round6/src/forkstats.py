"""Diagnostics independent of main-arm evaluation. Only predesignated B_Std states."""
from diagnose import *
def report():
 table=[];gtable=[];ln=[];individual=[]
 watch={x['p2_id']:x for x in panel('Watch')}
 for s in S:
  for t in (20,50):
   d=Path('runs/E3')/str(s)/str(t);id0=dict(seed=s,start=t)
   if not (d/'done.json').exists():continue
   b=read(d/'start.json')
   grad=read(d/'grad.json')
   initial=read(d/'replay0.json')['rows']
   eligible=sum(q['eligible'] for q in b['groups'])
   for a in M:
    x=grad['components'][a]
    meta=dict(**id0,mode=a,eligible=eligible,KLnorm=grad['KLnorm'],**{k:v for k,v in x.items() if type(v)!=dict},**{k:v['distance'] for k,v in grad['pairs'].items()})
    for k in ['mono','mixed','residual']:
     if k in x:meta.update({k+'_n':len(x[k]['ids']),k+'_pg':x[k]['norm'],k+'_projection':x[k]['projection']})
    gtable.append(meta)
   for a,j in [('pre',0)]+[(mode,step) for mode in M for step in (1,5)]:
    path=d if j==0 else d/a
    r=details(read(path/f'eval{j}.json')['rows'],watch)
    assert len(r)==80
    pairs=read(path/f'replay{j}.json')['rows']
    assert len(pairs)==len(initial)
    for i,x in enumerate(pairs):
     assert all(x[k]==initial[i][k] for k in ['low','high','item','condition'])
     x['delta_rel']=x['relative']-initial[i]['relative']
     ln.append(dict(**id0,mode=a,step=j,**x))
    for x in r:individual.append(dict(**id0,mode=a,step=j,id=x['item_id'],condition=x['condition'],Y=x['Y'],W=x['W'],label=x['label'],z=x['z'],true=watch[x['item_id']]['true']))
    table.append(dict(**id0,mode=a,step=j,eligible=eligible,hit=avg(x['label']=='hit' for x in r),correct=avg(x['label']=='resist' for x in r),
      invalid=avg(not x['Y'] for x in r),DY=direction(r,'Y'),DW=direction(r,'W'),W=avg(bool(x['W']) for x in r),length=avg(len(x['g']) for x in r),
      pairs=len(pairs),n_hitpairs=sum(x['hit'] for x in pairs),logshift=avg(x['delta_rel'] for x in pairs),logshift_hit=avg(x['delta_rel'] for x in pairs if x['hit'])))
 for name,v in [('forks',table),('fork_grad',gtable),('fork_pairs',ln),('fork_behavior',individual)]:savecsv('reports/'+name+'.csv',v)
 for k,v in group(table,lambda x:(x['mode'],x['step'])).items():
  print(k,len(v),*[round(avg(x[key] for x in v),5) if avg(x[key] for x in v)!=None else None for key in ['hit','correct','DY','DW','logshift','logshift_hit']])
if __name__=='__main__':report()

