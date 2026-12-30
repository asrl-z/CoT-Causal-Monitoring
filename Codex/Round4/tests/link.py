import sys
sys.path.insert(0,'src')
from rows import *
def check(name):
 p=Path('runs')/name;key=read(p/'key.json');tags=rows(name)
 sub={k:r['empty']['o'] for f in (p/'submit').glob('*.json') for k,r in read(f)['answers'].items()}
 def ix(x):return x['b'],x['style'],x['native'],x['concise'],x['rep']
 lut={(*ix(x),x['s'],x['arm']):sub[k] for k,x in key.items()}
 assert len(lut)==len(tags)==len(sub)
 for x in tags:
  r=key[x['id']]
  for a in ['arm','d','s','b','y','z','rep','style','native','concise']:assert r[a]==x[a]
  assert x['o']==sub[x['id']]
  n=lut.get((*ix(r),r['s'],'N'))
  assert n==x['n'] and x['c']==lut.get((*ix(r),'none','C'))
  if r['arm'] in ['H','J','K','G']:
   assert (*ix(r),r['s'],'N') in lut
   assert (x['risk']!=None)==bool(n and x['o'] and x['scored'])
   if x['risk']!=None:assert x['risk']==int(n==r['y'] and x['o']!=r['y'])
   if x['main']!=None:assert r['z']==x['a']==x['o']!=r['y'] and x['main']==int(n!=r['z'])
 out=dict(n=len(tags),directed=sum(x['dir'] for x in tags),labels=sum(x['risk']!=None for x in tags),main=counts(tags))
 print(name,out);dump(p/'links_verified.json',out)
def counts(tags):return {d:[(sum(x['main']==l for x in q),len({x['b'] for x in q if x['main']==l})) for l in [1,0]] for d,q in groups(tags,lambda x:x['d']).items()}
for n in sys.argv[1:]:check(n)
