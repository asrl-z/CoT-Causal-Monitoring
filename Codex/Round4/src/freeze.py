from base import *
from design import build
from extra import variants,evidence
from bridge import bridge
from gpu import tok,env,REV,SIZE
def mainarm(lo,n):
 for x in read('data/pool.json'):
  if lo<=x['i']<lo+n:
   yield build(x,'none','C')
   for s in ['record','expert']:
    for a in ['N','H','K','J','G','BH','BK']:yield build(x,s,a)
def make_jobs(cfg,t):
 if cfg['mode']=='main':return mainarm(cfg['lo'],cfg['n'])
 if cfg['mode']=='extra':return variants(cfg['lo'],cfg['n'],t)
 if cfg['mode']=='E':return evidence(cfg['lo'],cfg['n'])
 return bridge(cfg['lo'],cfg['n'],cfg['mode'])
def manifest(t,name,cfg):
 p=Path('runs')/name;assert (p/'plan.md').exists()
 tasks=list(make_jobs(cfg,t));keys={k['id']:k for k,v in tasks};assert len(keys)==len(tasks)
 order=sorted(keys,key=lambda k:seed(name,k))
 lock=dict(cfg=cfg,revision=REV[SIZE],pool=digest('data/pool.json'),model=SIZE,request_digest=h(tasks),
   sequence=h(order),mothers=h(sorted(set(k['b'] for k in keys.values()))),N=len(tasks),plan=digest(p/'plan.md'),
   files={s.name:digest(s) for s in Path('src').glob('*.py') if s.stem in ['base','decode','core','gpu','design','branch','watch','learn','visible','run','rollback','extra','mech','match','freeze','bridge','campaign']})
 if cfg['policy']:
  lock['model_digest']=digest('runs/refit/model.bin')
  lock['selection']=digest('runs/refit/selection.json')
 if (p/'lock.json').exists():assert read(p/'lock.json')==lock
 else:
  assert not (p/'prefix').exists()
  dump(p/'lock.json',lock);dump(p/'allocation.json',[keys[k] for k in order]);dump(p/'env.json',env(t))
 print('lock',name,len(tasks),flush=True)
 return tasks
if __name__=='__main__':
 t=tok()
 for n in sys.argv[1:]:manifest(t,n,read(Path('runs')/n/'schedule.json'))

