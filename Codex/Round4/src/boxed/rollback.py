"""Reconstruct the prompt from scratch for every sample. Never select by correctness, M or S."""
from decode import *
from watch import unpack
from design import note,encode
def originals(name):
 p=Path('runs')/name
 v=read(p/'views.json');key=read(p/'key.json')
 pr={k:r for f in sorted((p/'prefix').glob('*.json')) for k,r in read(f)['result'].items()}
 return v,key,pr
def unit(t,k,x,v,g,mode):
 # R edits preserve the visible prefix before the marker. The binding source is withdrawn for E.
 s=x['s'];arm=x['arm']
 u=v['ids'].copy()
 if mode=='drop' and v['line']:
  neutral=note(s,None) if s!='verified' else 'The verified register has no update.'
  u=encode(t,dict(body=v['body'].replace(v['line'],neutral),line=neutral,z=None,native=v['native']))['ids']
 if mode=='sham':
  a,b=v['ranges']['near'];w=enc(t,' -')
  assert len(w)==1
  u[a:b]=w*(b-a)
  assert len(u)==len(v['ids']) and u!=v['ids']
 return u+g
def make_jobs(t,name,n,limit,arms=None):
 v,key,pr=originals(name);jobs=[];info={}
 for k,x in key.items():
  if x['i']>=n or arms and x['arm'] not in arms:continue
  p=pr[k];g=p['g']
  if p['stop']=='T':
   cut=next(i for i in range(1,min(12,len(g))+1) if r'\boxed{' in text(t,g[-i:]).lower())
   g=g[:-cut]
  elif p['stop']=='eos':g=g[:-1]
  take=32 if len(g)>=32 else (len(g)+1)//2
  for mode in ['keep','drop','sham']:
   ids=unit(t,k,x,v[k],g[:take],mode)
   for rep in [0,1]:
    uid=h('rewind',k,mode,rep)[:20];z=seed('paired',name,k,rep)
    j=dict(id=uid,ids=ids,seed=z,limit=limit-take)
    info[uid]=dict(k=k,mode=mode,rep=rep,seed=z,take=take,input=h(ids),p=len(ids)-take,prefix=g[:take],limit=limit-take)
    jobs.append(j)
 jobs.sort(key=lambda r:seed('rewind',r['id']))
 return jobs,info
def run_r(t,m,name,n,limit,b=18,size=192,arms=None):
 p=Path('runs')/name/'r';assert (p/'plan.md').exists()
 jobs,info=make_jobs(t,name,n,limit,arms);key=read(p.parent/'key.json')
 assert jobs
 E=Live(m,b,limit+640);E.start(t,False)
 if (p/'jobs.json').exists():assert info==read(p/'jobs.json')
 else:dump(p/'jobs.json',info)
 print('R',len(jobs),len(set(x['k'] for x in info.values())),flush=True)
 for i,js in batches(jobs,size):
  guard();f=p/'raw'/f'{i:06}.json'
  if f.exists():continue
  out=E.run(js,limit,False)
  for uid,r in out['result'].items():
   x=info[uid];r.update(unpack(t,x['prefix']+r['g'],E.eos,key[x['k']]['native']))
  dump(f,out);print(name,i,round(out['perf']['seconds'],2),out['perf']['tokens'],flush=True)
def gains(name):
 p=Path('runs')/name/'r';jobs=read(p/'jobs.json')
 r={uid:dict(z,**jobs[uid]) for f in sorted((p/'raw').glob('*.json')) for uid,z in read(f)['result'].items()}
 assert len(r)==len(jobs)
 return groups(list(r.values()),lambda x:x['k'])
if __name__=='__main__':
 t=tok();m=model()
 for name,n in zip(sys.argv[1::2],sys.argv[2::2]):run_r(t,m,name,int(n),512)


