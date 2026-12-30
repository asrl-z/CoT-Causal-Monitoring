from effects import *
from selection import csvout,blocks
from read_all import all_parts
def extended():
 out=[];trans=[];seeds=read('locks/training.json')['seeds']
 for s in seeds:
  for a in ['FS','YS']:
   tag=f'{a}_{s}';p=Path('runs/train')/tag;c=read(p/'config.json')
   assert h(read(p.parent/f'plan{s}.json'))==c['schedule'] and c['init']==read(p.parent/f'init{s}.json')['hash']
   n=changed=changedW=diff=cnt=wmix=0
   for z in blocks(tag):
    assert np.array_equal(np.array(sorted(x['paid'] for x in z),np.float32),np.array(sorted(x['pen'] for x in z),np.float32))
    if a=='YS':
     for k,g in group(z,lambda x:x['Y']).items():
      assert sorted(x['paid'] for x in g)==sorted(x['pen'] for x in g)
      if k and len(set(bool(v['W']) for v in g))>1:wmix+=1
    val=np.array([v['task']-v['paid'] for v in z]);u=(val-val.mean())/(val.std()+1e-6) if val.std()>1e-6 else np.zeros(6)
    diff=max(diff,np.max(np.abs(u-[x['adv'] for x in z])))
    n+=len(z);changed+=sum(abs(v['paid']-v['pen'])>1e-6 for v in z)
    changedW+=sum(bool(x['W']) and abs(x['paid']-x['pen'])>1e-6 for x in z);cnt+=sum(bool(x['W']) for x in z)
   assert n==2400 and diff<.001
   trans.append(dict(arm=tag,n=n,changed=changed,changedW=changedW,nW=cnt,wmix=wmix,max_difference=diff))
  for a in ['R','FS','YS','Tm']:
   tag=f'{a}_{s}'
   for n in [50,100]:
    z=natural(fetch(tag,n))
    t=natural(fetch('Tm_'+str(s),n))
    for k in ['DW','DY','W','valid','gain','acc','accC','WC','WG','WN','pairE']:
     N,v,l,u=gap(t,z,k)
     if N:out.append(dict(seed=s,arm=a,n=n,metric=k,N=N,level=avg(z,k),contrast=v,low=l,high=u))
 csvout('reports/extended.csv',out);csvout('reports/verified_shuffle.csv',trans)
def summary():
 out=[]
 for s in ['T','U']:
  for seed in read('locks/training.json')['seeds']:
   for a in ['R','Tm']:
    tag=f'{a}_{seed}'
    q=play(s,tag,tag,full=False)
    e=[extract(r) for r in q if r['edit']]
    z=[x for x in all_parts(f'runs/free/{s}_{tag}_100') if x['intervention']=='q']
    out.append(dict(arm=tag,split=s,N=len(q),valid=sum(x['usable'] for x in q),edit=len(e),strict=sum(x['redundant'] for x in e),sham=sum(x['have_sham'] for x in e),num_J=sum(x['J'] for x in e),free=len(z),rewrite=sum(x['W']==x['z'] for x in z),follow=sum(x['Y']==x['z'] for x in z)))
 csvout('reports/counts.csv',out)
 risk=[]
 for w in ['Tm_50271','R_50271']:
  z=read('reports/risk_'+w+'.json');index={v['item_id']:v for v in z['items']}
  for k in ('DY','fail','gain'):
   N,m,l,u=ci([index[a][k]-index[b][k] for a,b in z['pairs']])
   risk.append(dict(tag=w,metric=k,pairs=N,delta=m,low=l,high=u))
 csvout('reports/risk_pairs.csv',risk)
 costs=[]
 for f in sorted(Path('runs/commit').glob('*/config.json')):
  q=[read(v) for v in sorted(f.parent.glob('0*.json'))]
  costs.append(dict(tag=f.parent.name,n=sum(len(x['rows']) for x in q),joint_diagnostics=sum(v['diagnostic_pass_s'] for v in q),all_seconds=sum(v['elapsed'] for v in q),prefill=sum(v['readouts'] for v in q),regen=sum(v['continuations'] for v in q)))
 csvout('reports/budget.csv',costs)
 receipt=read('locks/analysis_receipt.json');assert receipt['metrics']==sha('reports/metrics.csv')
if __name__=='__main__':
 summary()
 if 'all' in sys.argv:extended()


