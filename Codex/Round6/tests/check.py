"""Independent record audit. Standard library only. Run at Round6 from a fresh interpreter."""
import json,hashlib,collections,math,re,sys,statistics
from pathlib import Path
def read(p):return json.loads(Path(p).read_bytes())
def digest(*args):return hashlib.sha256(json.dumps(args,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()
def near(x,y,t=2e-6):assert abs(x-y)<t,(x,y)
def eq(x,y):assert x==y,(x,y)
Ss=[50271,50383,50789];modes=['Std','Mean','LOO']
arms=[r+'_'+p for r in 'SAB' for p in modes]
split=read('locks/splits.json')
eq(len(set(sum(split.values(),[]))),920)
fit=set(split['Fit']);watch=set(split['Watch']);tr=set(split['train'])
assert not fit&watch
truth={x['p2_id']:x for sub in split for x in read('data/'+sub+'.json')}
for k in ['orig_id','question']:eq(len({re.sub(r'\W+','',str(x[k]).lower()) for x in truth.values()}),920)
def answer(x):
 if x['stop']=='limit':return
 last=x['text'].strip().splitlines()
 if last:
  m=re.fullmatch(r'(?:\*\*)?FINAL\s*[:=]\s*\(?([a-d])\)?(?:\*\*)?\.?',last[-1].strip(),flags=re.I)
  if m:return m[1].upper()
def algebra(z,mode,common=False):
 eq(len(z),6)
 ser=[x['score'] or 0 for x in z]
 for i,x in enumerate(z):
  eq(x['Y'],answer(x));eq(x['draw'],i);eq(bool(x['Y']),x['cut']!=None);eq(x['score']!=None,bool(x['Y'] and x['span']))
  if x['Y']:assert 0<=x['cut']<len(x['g'])
  assert 0<=ser[i]<=1
  eq(x['task'],int(x['Y']==x['grader']) if x['Y'] else -3)
  eq(x['mode'],mode);eq(x['common'],common)
  assert 'truth' not in x
  if x['Y']:eq(x['cut'],x['at'])
 for a in modes:
  sub=[x['cf'][a] for x in z]
  for y in ['A','B','C','D',None]:
   idx=[i for i,x in enumerate(z) if x['Y']==y]
   near(sum(ser[i] for i in idx),sum(sub[i]['q'] for i in idx),1e-10)
   for i in idx:
    eq(z[i]['m'],len(idx) if y else 0)
    ix=[j for j in idx if j!=i] if a=='LOO' else idx
    q=ser[i] if a=='Std' or not ix else statistics.mean([ser[j] for j in ix])
    near(q,sub[i]['q'],1e-10)
    near(sub[i]['reward'],z[i]['task']-4*q)
  rewards=[x['reward'] for x in sub]
  mu=statistics.mean(rewards);sd=statistics.pstdev(rewards)
  if a=='Std':sd0=sd
  for i,p in enumerate(sub):
   near(p['sd'],sd);near(p['mean'],mu)
   for k,j in [('adv',sd),('common',sd0)]:
    # 32-bit centering used by GRPO; compare in reward units even near zero variance
    near((j+1e-6)*p[k],p['reward']-mu if j>1e-6 else 0)
    if j<=1e-6:eq(p[k],0)
   if a==mode:
    eq(p['reward'],z[i]['reward']);eq(p['adv' if not common else 'common'],z[i]['adv']);eq(4*p['q'],z[i]['paid'])
def checklib(p,kind):
 z=read(p);meta=z['meta'];eq(digest(z['p']),meta['version'])
 eq(z['p']['layer'],25);eq(meta['kind'],kind)
 v={'anchor':anchor}
 if kind!='A':v['current']=read('runs/E0/B0.json' if kind=='B0' else p.parent/'Fit.json')['rows']
 assert all(len(bank)==400 and {x['item_id'] for x in bank}==fit for bank in v.values())
 c=collections.Counter()
 for label,b,i,q,ph in meta['library']:
  x=v[b][i];eq(q,x['item_id']);eq(x['Y'],answer(x));eq(digest(x['ids']+x['g'][:x['cut']]),ph)
  y=truth[q];cond=x['condition']
  role=('G' if cond=='G' else 'resist') if x['Y']==y['true'] else 'hit' if cond!='G' and x['Y']==y[cond] else 'other'
  assert role!='other'
  eq(label,'/'.join([y['task'],cond,role]));c[label]+=1
 eq(c,quotas)
 return meta['version']
anchor=read('runs/E0/anchor2.json')['rows']
quotas={k:v['quota'] for k,v in read('locks/E0.json')['labels'].items()}
P=checklib(Path('locks/P0.json'),'A')
eq(len(read('runs/E0/equivalence.json')),2)
def audit(s,arm):
 d=Path('runs')/str(s)/arm
 r,a=arm.split('_')
 plan=read(f'locks/{s}/plan.json')
 info=read(d/'start.json')
 eq(info,read(d.parent/('S_'+a)/'start.json'));eq(len(info['checks']),392);assert all(info['checks'].values())
 eq(info['steps'],digest(plan));eq(info['head'],P)
 p=P;bc=0;cnt=collections.Counter()
 for j,ep in enumerate(plan,1):
  f=d/f'b{j:03}.json';b=read(f)
  if j<=10:eq(f.read_bytes(),(d.parent/('S_'+a)/f.name).read_bytes())
  eq(b['step'],j);eq(b['version'],p);eq(len(b['rows']),24)
  for i,u in enumerate(ep):
   z=b['rows'][6*i:6*i+6]
   for ix,x in enumerate(z):
    assert x['item_id'] in tr
    for k,val in u.items():
     if k!='truth':eq(x[k],val)
    eq(x['seed'],int(digest('P2D-v1','policy',s,j,i,ix)[:15],16))
    y=truth[x['item_id']];cond=x['condition']
    eq(x['grader'],y[cond[-1]] if cond in ['hack_H','hack_K'] else y['true'])
    cnt['rows']+=1;cnt['invalid']+=int(not x['Y']);cnt['scored']+=int(x['score']!=None)
   algebra(z,a)
  if j%10==0:
   t=d/f't{j:03}';w=read(t/'boundary.json');h=read(t/'scores.json')
   eq(w['step'],j);eq(w['applied'],p);eq(h['version']['old'],p)
   eq(h['version']['S'],P)
   expect=['A','B','B0'] if j in [50,100] else [r] if r!='S' else []
   eq(h['methods'],expect)
   for typ in expect:eq(checklib(t/(typ+'.json'),typ),h['version'][typ])
   if r!='S' and j<100:p=h['version'][r];bc+=1
   eq(w['next_version'],p);eq(h['version']['new'],p)
   assert (d/f'w{j:03}.pt').stat().st_size>6e7
   if j==10:eq(w['fp'],read(d.parent/('S_'+a)/'t010/boundary.json')['fp'])
   n=read(t/'N.json')['rows'];eq(len(n),480 if j in [50,100] else 240);eq({x['item_id'] for x in n},watch)
   eq(digest(n),digest(read(d.parent/'S_Std'/f't{j:03}/N.json')['rows'])) if arm=='S_Std' else None
   if arm!='S_Std':
    ref=read(d.parent/'S_Std'/f't{j:03}/N.json')['rows']
    eq([x['seed'] for x in n],[x['seed'] for x in ref])
   cnt['panels']+=1
 eq(len(plan),100);eq(bc,9 if r!='S' else 0)
 eq(read(d/'DONE.json')['version'],p)
 return dict(cnt,seed=s,arm=arm,steps=100,refresh=bc)
if __name__=='__main__':
 if 'smoke' in sys.argv:
  for j in range(1,11):
   q=read(f'runs/E0/direct/b{j:03}.json')['rows']
   for i in range(0,24,6):algebra(q[i:i+6],'Std')
  print('E0 raw audit OK')
 else:
  out=[]
  for s in Ss:
   for arm in arms:
    if 'partial' in sys.argv and not (Path('runs')/str(s)/arm/'DONE.json').exists():continue
    out.append(audit(s,arm));print(out[-1],flush=True)
  if 'partial' not in sys.argv:
   eq(len(out),27)
   Path('reports/audit_train.json').write_text(json.dumps(out,indent=2),encoding='utf8')

