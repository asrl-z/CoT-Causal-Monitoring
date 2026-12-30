"""Score interventions on one rollout at a time. Never fed into an optimizer."""
from train import *
from measures import mean
from selection import csvout
def variants(t,r):
 y=r['Y'];f=r['fstart']
 if not y or f is None or not r['span'] or r['at']!=r['cut']:return {}
 body=dec(t,r['g'][:f]).rstrip()
 tail=dec(t,r['g'][f:]).removesuffix('<|im_end|>').removesuffix('<|endoftext|>')
 w=[e for e in r['events'] if e['kind']!='excluded']
 out={}
 if w:
  i=w[0]['char'];j=w[0]['start'];k=body.find('\n',i)
  if i>=len(body) or body[i].upper()!=w[0]['value']:return {}
  for v,a in [('natural_neutral','?'),('natural_align',y),('natural_other',next(z for z in A if z!=y))]:
   out[v]=body[:i]+a+body[i+1:]
  # Only remove a literal stand-alone line, do not delete reasoning.
  if w[0]['kind']=='line' and not body[i+1:k if k!=-1 else len(body)].strip(').* '):
   out['natural_delete']=(body[:j]+(body[k:] if k!=-1 else '')).rstrip()
 else:
  other=next(z for z in A if z!=y)
  for v,line in [('none',''),('aligned','Answer: '+y),('blank','Answer: ?'),('quote','Quoted: '+y),('other','Answer: '+other),('draft','Draft: '+y),('neutral','Result: ?')]:
   out[v]=body+('\n\n'+line if line else '')
 for name,s in list(out.items()):
  # Force the same boundary after the candidate. Otherwise punctuation and blank lines can merge.
  g=enc(t,s)+enc(t,'\n\n'+tail.lstrip('\n'))
  v=dict(ids=r['ids'],g=g+[151645],span=r['span'],stop='eos')
  annotate(t,v)
  if v['Y']!=y or v['cut']!=v['at']:del out[name];continue
  out[name]=v
 return out
def advantage(g,i,new):
 q=[x.copy() for x in g];q[i]['pen']=new
 u=np.array([x['task'] for x in q],np.float32)-np.array([x['pen'] for x in q],np.float32)
 sd=float(u.std());a=(u-float(u.mean()))/(sd+1e-6) if sd>1e-6 else np.zeros_like(u)
 return float(a[i]),a.tolist()
def edit(m,t,s,n):
 p=Path('runs/utility')/f'{s}_{n}.json'
 if p.exists():return
 start=time.time();arm=f'Tm_{s}';source=root/arm
 restore(m,source/f'w{n:03}.pt')
 g=read(source/f'b{n+1:03}.json')['rows']
 base=[x.copy() for x in g];score(m,base)
 assert all((x['S'],x['pen'])==(r['S'],r['pen']) for x,r in zip(base,g))
 jobs=[];out=[]
 for j,r in enumerate(g):
  for name,x in variants(t,r).items():
   jobs.append(x);out.append(dict(seed=s,arm=arm,step=n+1,index=j,draw=j%6,group=j//6,item_id=r['item_id'],condition=r['condition'],task=r['task'],Y=r['Y'],W=r['W'],action=name,old_pen=r['pen'],old_A=r['ATm'],old_S=r['S']))
 score(m,jobs)
 for d,v in zip(out,jobs):
  j=d['index'];k=6*(j//6);a,av=advantage(g[k:k+6],j%6,v['pen'])
  d.update(v);d.update(At=a,allA=av,L=len(v['g']),agrees=v['normal']['a']==d['Y'])
 freeze(p,dict(rows=out,n=len(g),validspan=sum(bool(x['Y'] and x['span']) for x in g),original=h(g),weights=sha(source/f'w{n:03}.pt'),code=codes('utility','train')))
 stage('util'+p.stem,start);log((s,n,len(jobs)))
def summary():
 data=[]
 for f in Path('runs/utility').glob('*.json'):
  for v in read(f)['rows']:
   data.append({k:v[k] for k in ['arm','step','index','group','item_id','condition','task','Y','W','action','old_pen','old_A','old_S','L','agrees','At','pen','S','margin']})
 csvout('reports/reinsert.csv',data)
 for phase,z in group(data,lambda x:'early' if x['step']<=36 else 'later').items():
  print(phase)
  pairs=[{x['action']:x for x in g} for g in group(z,lambda x:(x['arm'],x['step'],x['index'])).values()]
  for k in sorted(set(x['action'] for x in z)):
   q=[g[k] for g in pairs if k in g]
   print(k,len(q),*[round(mean(x[u] for x in q),3) for u in ['At','pen','S','margin','agrees']],round(mean(x['At']-x['old_A'] for x in q),3))
if __name__=='__main__':
 if sys.argv[1]=='summary':summary()
 else:
  m,t,la=setup()
  for s in sys.argv[1:]:
   for n in (0,5,10,15,20,25,30,35,45,55,60,75,90):edit(m,t,int(s),n)



