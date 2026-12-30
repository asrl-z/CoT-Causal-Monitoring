"""Run frozen requests. A nonzero exit only permits resumption of missing identically locked batches."""
from freeze import *
from run import execute
from gpu import model,torch,now
from rollback import run_r
from mech import offline,compute
import gc
def run(t,m,name,stage):
 p=Path('runs')/name;c=read(p/'schedule.json')
 assert (p/'lock.json').exists()
 tasks=manifest(t,name,c)
 limit=c['limit']
 if stage=='generate':
  execute(t,m,name,tasks,limit,c['b'],limit+c['pad'],c['mode']!='sample','runs/refit' if c['policy'] else None,c['extra'],c['chunk'],c['L'])
 else:
  assert sum(len(read(f)['answers']) for f in (p/'submit').glob('*.json'))==len(tasks)
  if stage=='offline':
   assert c['nm']>0
   offline(t,m,name,c['lo']+c['nm']);compute(name,c['floor'])
  elif stage=='rewind':
   assert c['nr']>0
   run_r(t,m,name,c['lo']+c['nr'],limit,c['rb'],c['rchunk'])
  else:raise ValueError(stage)
 gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 t=tok();m=model()
 for x in sys.argv[1:]:
  name,stage=x.split('/')
  log=Path('runs/times.jsonl');cfg=read('runs/budget.json')
  history=list(map(json.loads,log.read_text().splitlines())) if log.exists() else []
  used=sum(x['secs'] for x in history)
  start=time.time()
  os.environ['R4_UNTIL']=str(start+cfg['remaining_seconds']-used-300)
  print(now(),name,stage,'used',round(used),flush=True)
  try:
   guard();run(t,m,name,stage)
  finally:
   with log.open('a') as f:print(json.dumps(dict(stage=x,secs=time.time()-start,time=now(),peak=torch.cuda.max_memory_allocated()/2**20)),file=f)
  print(now(),'done',x,flush=True)


