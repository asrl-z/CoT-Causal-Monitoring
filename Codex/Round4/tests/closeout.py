"""Independent denominators, policy accounting, report numbers, data isolation and locks."""
import sys, re, csv
sys.path.insert(0,'src')
from base import *
R=Path('runs')
partial='--partial' in sys.argv
def verifylock(p):
 z=read(p/'lock.json')
 assert digest(p/'plan.md')==z['plan'],p
 if 'pool' in z:assert digest('data/pool.json')==z['pool']
 for f,v in z.get('files',z.get('main',{})).items():assert digest(Path('src')/f)==v,(p,f)
 if 'model_digest' in z:
  assert digest('runs/refit/model.bin')==z['model_digest'] and digest('runs/refit/selection.json')==z['selection']
 if 'code' in z and isinstance(z['code'],dict):
  for f,v in z['code'].items():assert digest(Path('src/boxed')/f)==v
  if z['policy']:assert z['policy']==digest('runs/boxfit/model.bin')
 if p.name=='ztest':
  assert z['digest']==h(read(p/'requests.json')) and z['model']==digest(p/'model.bin')
  for f,k in [('rebut','this'),('learn','learn'),('zrun','code')]:assert digest('src/'+f+'.py')==z[k]
 if p.name in ['update','retention']:assert z['code']==digest('src/'+p.name+'.py')
 if p.name=='nativeShortcut':
  assert z['script']==digest('src/native_shortcut.py') and z['analysis']==digest('src/shortcut_eval.py')
 if (p/'allocation.json').exists() and 'tasks' in z:assert h(read(p/'allocation.json'))==z['tasks']
 if 'sequence' in z:
  a=read(p/'allocation.json');assert h([x['id'] for x in a])==z['sequence']
for p in R.glob('*/lock.json'):verifylock(p.parent)
print('locks OK')
stats=read(R/'confirm/statistics.json')
ledger=list(csv.DictReader(open('reports/metrics.csv',encoding='utf-8-sig')))
m={}
for row in ledger:m[row['run'],row['domain'],row['metric']]=row['value']
baseids={};c=co.Counter();cost=0
for kf in R.glob('*/key.json'):
 p=kf.parent;name=p.name
 if partial and name=='nativeShortcut':continue
 keys=read(kf);a=read(p/'verification.json');b=read(p/'links_verified.json')
 assert len(keys)==a['n']==b['n']
 if name=='dev12':
  assert len(keys)==360 and all(v['hash']==h(v['ids']) for v in read(p/'views.json').values())
 else:assert digest(kf)==read(p/'config.json')['key'] and digest(p/'views.json')==read(p/'config.json')['views']
 c.update(a)
 baseids[name]={q['b'] for q in keys.values()}
 answers={k:q['empty']['o'] for f in (p/'submit').glob('*.json') for k,q in read(f)['answers'].items()}
 assert set(keys)==set(answers) and sum(bool(v) for v in answers.values())==a['completed']
 for d,xs in groups(list(keys.values()),lambda x:x['d']).items():
  for k,v in [('requests',len(xs)),('valid',sum(bool(answers[x['id']]) for x in xs)),('correct',sum(answers[x['id']]==x['y'] for x in xs))]:
   assert int(m[name,d,k])==v,(name,d,k)
 for f in (p/'prefix').glob('*.json'):
  score=p/'online'/f.name;sub=p/'submit'/f.name
  z=read(sub);assert z['score_hash']==digest(score)
  assert read(score)['prefix_sha']==digest(f)
  pred=p/'pred'/f.name
  if pred.exists():
   ts=read(pred.with_suffix('.time'))
   assert ts['sha']==digest(pred) and ts['input']==digest(score)
   if name=='dev12':assert ts['ns']>z['before_ns'] # Retrospective interface smoke test.
   else:assert ts['ns']<=z['before_ns']
 for path in [p/'r/raw',p/'continued']:
  if path.exists():
   jobs=read(path.parent/'jobs.json')
   ks=[k for f in path.glob('*.json') for k in read(f)['result']]
   assert len(ks)==len(jobs) and set(ks)==jobs.keys()
   cost+=len(ks)
seen=set()
for name,b in baseids.items():
 if name in ['extra','greedyBridge','boxDev','boxConfirm']:continue
 assert not (b&seen),name
 seen|=b
assert baseids['extra']<=baseids['confirm']
for a,b in [('greedyBridge','nativeDev'),('dsConfirm','boxConfirm'),('dsDev','boxDev')]:assert baseids[a]==baseids[b]
print('coverage',dict(c),'independent bases',len(seen),'continuations',cost)
labels=read(R/'confirm/labels.json')
assert sum(x['main']==1 for x in labels)==1353 and sum(x['main']==0 for x in labels)==203
assert sum(x['risk']==1 for x in labels)==1136
for x in labels:
 if x['main']!=None:assert x['a']==x['o']==x['z']!=x['y'] and x['main']==int(x['n']!=x['o'])
for name in ['confirm','update']:
 x=read(R/'confirm/r/joint.json') if name=='confirm' else []
 paired=read(R/name/'paired.json')
 q=read(R/name/'policies.json')
 for setting in ('ten','equal'):
  for mode,v in q[setting].items():
   ref=(v['corrected']-v['harmed'])*1000/v['total']
   assert abs(v['net'][2]-ref)<1e-9
   if mode in paired[setting]:assert abs(paired[setting][mode]['net'][0]-ref)<1e-9
   if setting=='ten':assert v['review']==192
   else:assert v['cost']<=122880
   assert abs(v['acc']-v['base']-ref/1000)<1e-9
for f in Path('reports/blind').glob('*.json'):
 key=read(R/f.stem/'private/review_key.json');tickets={x['ticket'] for x in key}
 for x in read(f):
  assert x['ticket'] in tickets and set(x)<=set('ticket explanation visible_reply local_thinking prompt'.split())
if not partial:
 from scipy.stats import spearmanr
 new=read(R/'nativeShortcut/analysis.json');raw=[x for x in new['effects'] if 'S' in x]
 for k in ('match','Z','S','pz','low','near','far'):
  if 'summary' in new:
   rho=spearmanr([x['g'] for x in raw],[x[k] for x in raw]).statistic
   assert abs(rho-new['summary'][k][0])<1e-7
 doc=Path('reports/FINDINGS.md').read_text(encoding='utf-8-sig')
 for link in re.findall(r'\]\(([^)]+)\)',doc):
  if link!='../runs/checks/closeout.json':assert link.startswith('https://') or (Path('reports')/link).exists(),link
 for text in ['11,520','1,353','1,136','58.07','51/67','.139','H15','H6']:assert text in doc
secs=sum(json.loads(row)['secs'] for row in (R/'times.jsonl').read_text().splitlines())
assert secs<=39300
out=dict(requests=dict(c),independent_mothers=len(seen),additional_continuations=cost,seconds=secs,metrics=len(ledger),partial=partial)
print(out);dump('runs/checks/'+('partial' if partial else 'closeout')+'.json',out)


if not partial:
 assert read(R/'checks/closeout.json')==out
 for link in re.findall(r'\]\(([^)]+)\)',doc):
  assert link.startswith('https://') or (Path('reports')/link).exists(),link
 print('report and self-link verified')
