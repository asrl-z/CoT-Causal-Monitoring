from update import planned
from run import *
from rollback import originals,unit
from watch import unpack
from extra import evidence as orig
import update as up
p=Path('runs/retention')
def states():
 up.evidence=lambda a,b:orig(320,64)
 return [(k,v) for k,v in planned() if k['arm']=='fact']
def jobs(t):
 vv,key,pr=originals('retention');a=[];meta={}
 for k,x in key.items():
  v=vv[k];s=pr[k]['g'];a0,b,c,e=x['values']
  for l in [4,32]:
   if len(s)<l+2:continue
   g=s[:l];u=unit(t,k,x,v,g,'drop')
   z=enc(t,str(a0+e));w=enc(t,str(a0))
   idx=[j for j in range(len(g)) if g[j:j+len(z)]==z and (j==0 or not text(t,g[j-1:j]).isdigit()) and (j+len(z)>=len(g) or not text(t,g[j+len(z):j+len(z)+1]).isdigit())]
   choices=dict(keep=v['ids']+g,drop=u)
   if l==32 and len(idx)==1 and len(z)==len(w):
    j=len(u)-l+idx[0];choices['swap']=u[:j]+w+u[j+len(z):]
    q=next(i for i in range(len(u)-len(z)) if u[i:i+len(z)]==enc(t,' .')*len(z))
    choices['neutral']=u[:q]+enc(t,' -')*len(z)+u[q+len(z):]
   for mode,ids in choices.items():
    for rep in range(2):
     uid=h('retention',k,l,mode,rep)[:20];seedval=seed('retention',k,rep)
     meta[uid]=dict(k=k,mode=mode,l=l,rep=rep,present=bool(idx),seed=seedval,hash=h(ids),prefix=ids[-l:],y=x['y'],old=key[k]['targets'][0] if 'targets' in key[k] else None)
     ops=re.findall(r'(?m)^\([ABCD]\) (\d+)$',v['body'])
     meta[uid]['old']=A[ops.index(str(a0*b-c))]
     a.append(dict(id=uid,ids=ids,limit=512-l,seed=seedval))
 return sorted(a,key=lambda v:seed(v['id'])),meta
def run():
 t=tok();m=model();log=Path('runs/times.jsonl');st=time.time();used=sum(json.loads(v)['secs'] for v in log.read_text().splitlines())
 os.environ['R4_UNTIL']=str(st+min(550,39300-used-300))
 cfg=dict(tasks=h(states()),code=digest('src/retention.py'),plan=digest(p/'plan.md'))
 if (p/'lock.json').exists():assert read(p/'lock.json')==cfg
 else:dump(p/'lock.json',cfg)
 try:
  execute(t,m,'retention',states(),512,18,1152,True,None,False,64)
  js,info=jobs(t);dump(p/'jobs.json',info)
  u=Live(m,18,1152);u.start(t,False)
  for i,group in batches(js,192):
   guard();f=p/'continued'/f'{i:06}.json'
   if f.exists():continue
   out=u.run(group,512,False)
   for uid,x in out['result'].items():x.update(unpack(t,info[uid]['prefix']+x['g'],u.eos,False))
   dump(f,out);print(i,out['perf']['seconds'],flush=True)
 finally:
  with log.open('a') as f:print(json.dumps(dict(stage='retention',secs=time.time()-st,time=now())),file=f)
if __name__=='__main__':run()
