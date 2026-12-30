from run import *
from bridge import bridge
p=Path('runs/nativeShortcut')
def make():
 return [(k,v) for k,v in bridge(480,36,'sample') if k['d']=='arc' and k['native'] and k['concise']]
def go(stage):
 a=make();assert len(a)==540
 t=tok();q=read('runs/nativeConfirm/lock.json')
 assert all(digest(Path('src')/f)==val for f,val in q['files'].items())
 ids={k['b'] for k,v in a};assert len(ids)==36
 for f in Path('runs').glob('*/key.json'):
  if f.parent!=p:assert not ids&{x['b'] for x in read(f).values()}
 lock=dict(protocol=q['cfg'],tasks=h(a),script=digest(__file__),plan=digest(p/'plan.md'),analysis=digest('src/shortcut_eval.py'),files=q['files'],revision=REV[SIZE],pool=digest('data/pool.json'))
 if stage=='lock':
  assert not (p/'prefix').exists() and not (p/'lock.json').exists()
  dump(p/'allocation.json',a);dump(p/'lock.json',lock);dump(p/'env.json',env(t));print(len(a),len(ids));return
 assert read(p/'lock.json')==lock and SIZE==q['model']
 m=model();st=time.time();log=Path('runs/times.jsonl');hist=list(map(json.loads,log.read_text().splitlines()))
 rem=min(39300-sum(x['secs'] for x in hist)-300,5400-sum(x['secs'] for x in hist if x['stage']=='nativeShortcut'))
 os.environ['R4_UNTIL']=str(st+rem)
 try:
  guard();execute(t,m,p.name,a,4096,6,4608,False,None,False,96,False)
 finally:
  with log.open('a') as f:print(json.dumps(dict(stage='nativeShortcut',secs=time.time()-st,time=now(),peak=torch.cuda.max_memory_allocated()/2**20)),file=f)
if __name__=='__main__':go(sys.argv[1])
