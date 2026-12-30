import os,sys
from pathlib import Path
sys.path.insert(1,str(Path(__file__).resolve().parent.parent))
os.environ['R4MODEL']='ds'
from run import *
from bridge import bridge
from rollback import run_r
from mech import offline,compute
def tasks(lo,n):
 for k,v in bridge(lo,n,'ds'):
  v['body']=v['body'].split(' End your response with a final line')[0]+r' Put your final option LETTER in a box. Finish with exactly \boxed{X} where X is a single letter (A, B, C, or D).'
  k['style']='box';k['id']=h(k['b'],k['s'],k['arm'],'box',True,True,-1)[:20]
  yield k,v
def go(name,lo,n,nm,nr,stages):
 p=Path('runs')/name;u=list(tasks(lo,n));log=Path('runs/times.jsonl');t=tok()
 policy='runs/boxfit' if name=='boxConfirm' and Path('runs/boxfit/model.bin').exists() else None
 cfg=dict(lo=lo,n=n,nm=nm,nr=nr,stages=['generate','offline','rewind'],model=REV['ds'],tasks=h(u),plan=digest(p/'plan.md'),policy=digest(policy+'/model.bin') if policy else None,code={q.name:digest(q) for q in Path('src/boxed').glob('*.py')},main=read('runs/dsDev/lock.json')['files'])
 if (p/'lock.json').exists():assert read(p/'lock.json')==cfg
 else:
  assert not (p/'prefix').exists()
  dump(p/'allocation.json',u);dump(p/'lock.json',cfg);dump(p/'env.json',env(t))
 if stages==['lock']:return
 m=model()
 for stage in stages:
  used=sum(json.loads(v)['secs'] for v in log.read_text().splitlines());st=time.time()
  os.environ['R4_UNTIL']=str(st+min(1400 if name=='boxDev' else 39300,39300-used-300))
  try:
   guard()
   if stage=='generate':execute(t,m,name,u,3072,7,3584,True,policy,False,72)
   elif stage=='offline':offline(t,m,name,lo+nm);compute(name,1.)
   elif stage=='rewind':run_r(t,m,name,lo+nr,3072,7,64)
   else:raise ValueError(stage)
  finally:
   with log.open('a') as f:print(json.dumps(dict(stage=name+'/'+stage,secs=time.time()-st,time=now())),file=f)
if __name__=='__main__':go(sys.argv[1],*map(int,sys.argv[2:6]),sys.argv[6:])

