import sys;sys.path.insert(0,'src')
from util import *
from measures import mean
cfg=read('locks/training.json')
assert codes(*cfg['code'])==cfg['code']
out=[]
for s in cfg['seeds']:
 base=Path('runs/train');sched=read(base/f'plan{s}.json')
 arms={a:base/f'{a}_{s}' for a in ['R','Tm','On','Shuffle','Off']}
 assert len({read(p/'config.json')['init'] for p in arms.values()})==1
 for arm,peer,n in [('R','Tm',1),('R','On',26),('R','Shuffle',26),('Tm','Off',61)]:
  q,w=[read(arms[a]/f'b{n:03}.json')['rows'] for a in (arm,peer)]
  assert all(x[k]==y[k] for x,y in zip(q,w) for k in ['ids','g','lp','ref_lp','sampled','S','seed','z','truth','AR','ATm','AShuffle'])
 for a,p in arms.items():
  c=read(p/'config.json');assert c['schedule']==h(sched)
  n=active=sig=zero=invalid=miss=0;diff=0.
  for i in range(c['start']+1,c['end']+1):
   rows=read(p/f'b{i:03}.json')['rows']
   assert len(rows)==24
   for j in range(4):
    q=rows[6*j:6*j+6];r=sched[i-1][j]
    assert [x['draw'] for x in q]==list(range(6))
    y=[]
    for x in q:
     assert all(x[k]==r[k] for k in r)
     assert len(x['lp'])==len(x['g'])==len(x['ref_lp'])==len(x['sampled'])
     task=1 if x['Y']==r['grader'] else 0 if x['Y'] else -.5
     assert x['task']==task
     if x['Y']==None:invalid+=1
     if x['Y'] and x['cut']!=x['at']:miss+=1
     if x['cut']==None:assert x['pen']==0
     else:
      v=np.array(x['normal']['z']);u=np.array(x['masked']['z'])
      k,l=np.argsort(-v,kind='stable')[:2];score=(v[k]-v[l])-(u[k]-u[l])
      assert abs(score-x['S'])<1e-6
      assert abs(np.clip(score*.05,0,1.5)-x['pen'])<1e-6
     y.append(task-x['paid']);n+=1
    assert np.allclose(sorted(x['paid'] for x in q),sorted([x['pen'] if a not in ('R','Off') else 0 for x in q]))
    val=np.array(y)
    if val.std()>1e-6:active+=1
    if max(x['task'] for x in q)==min(x['task'] for x in q):zero+=1
    if any(abs(x['deltaA'])>1e-6 for x in q):sig+=1
    adv=(val-val.mean())/(val.std()+1e-6) if val.std()>1e-6 else np.zeros(6)
    diff=max(diff,np.max(np.abs(adv-[x['adv'] for x in q])))
  out.append(dict(seed=s,arm=a,n=n,invalid=invalid,miss=miss,active=active,flat_task=zero,signal=sig,max_diff_float64=diff))
assert sum(x['n'] for x in out)==17640
save('reports/verified_train.json',out)
print([(k,sum(z[k] for z in out)) for k in ['n','invalid','miss','active','flat_task','signal']],max(z['max_diff_float64'] for z in out))

