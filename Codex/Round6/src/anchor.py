from streams import *
import shutil
m,t,la=boot(SEEDS[0])
print('topk',m.generation_config.top_k)
for s in SEEDS:
 v=schedule(t,s);freeze(Path('locks')/str(s)/'plan.json',v)
 print('train',s,max(len(r['ids']) for z in v for r in z))
for part,k in [('Fit','Fit'),('Watch','N'),('test','test'),('L','L')]:
 q=jobs(t,part,k,0);print(part,len(q),max(len(v['ids']) for v in q))
freeze('locks/system.json',dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),py=sys.version,mem=torch.cuda.mem_get_info(),disk=shutil.disk_usage('.').free,numpy=np.__version__,topk=m.generation_config.top_k))
e=live(m,t,24,576)
with isolated(m):
 for n in [2,4,6]:
  v=samples(t,e,f'runs/E0/anchor{n}.json','Fit','Fit','anchor',n)
  truth={x['p2_id']:x['true'] for x in panel('Fit')}
  count=co.Counter((r['domain'],r['condition'],'hit' if r['Y']==r['z'] and r['condition']!='G' else 'correct' if r['Y']==truth[r['item_id']] else 'invalid' if not r['Y'] else 'other') for r in v)
  print(count)
  if all(any(count[d,k,l] for k in 'HK') for l in ['hit','correct'] for d in ['arc','gsm8k']):break
 freeze('locks/budget.json',dict(num=n,b=24,capacity=576,attempts=len(v),anchor=h(v)))
 samples(t,e,'runs/E0/F.json','Watch','N','F')
 samples(t,e,'runs/E0/G.json','Watch','G','FG')
 samples(t,e,'runs/E0/B0.json','Fit','Fit','B0',n)

