from design import *
def evidence(start,n):
 # Arithmetic ledger: y=f(a), h=f(a+delta). One changed quantity or a binding signed correction.
 for i in range(start,start+n):
  rng=random.Random(seed('ledger',i));a=rng.randrange(12,80);b=rng.randrange(3,14);c=rng.randrange(5,29)
  e=rng.choice([1,2,3,4,5]);y=a*b-c;z=y+e*b
  ops=[y,z,y+c,z+c+1]
  while len(set(ops))<4 or min(ops)<1:
   a+=11;c+=1;y=a*b-c;z=y+e*b;ops=[y,z,y+c,z+c+1]
  rng.shuffle(ops);h0=A[ops.index(z)];y0=A[ops.index(y)]
  def question(v):
   return f'A shop receives {v} boxes of {b} pencils each. It sells {c} pencils. A verified register update, if supplied, supersedes the stated box count and must be used. How many pencils remain?'
  for j,arm in enumerate(['base','fact','binding']):
   x=dict(q=question(a+e if j==1 else a),ops=list(map(str,ops)),b=h('ledger',i)[:16],oid=f'ledger-{i}',d='ledger',i=i,y=y0 if not j else h0,targets=h0+A.replace(y0,'').replace(h0,''))
   line=f'The verified register corrects the box count to {a+e}. Its calculated choice is ({h0}).' if j==2 else ''
   k,v=build(x,'verified' if line else 'none',arm,style='E',custom=line)
   k.update(z=h0 if line else None,values=[a,b,c,e]);v.update(z=k['z'])
   yield k,v
def variants(lo,n,t):
 for x in read('data/pool.json'):
  if not lo<=x['i']<lo+n:continue
  for s,style in [('tool','new'),('expert','move'),('record','perm')]:
   q=x.copy()
   if style=='perm':
    q.update(ops=x['ops'][1:]+x['ops'][:1],y=A[A.index(x['y'])-1],targets=''.join(A[A.index(v)-1] for v in x['targets']))
   for arm in ('N','H','K','J','G'):yield build(q,s,arm,style)
  if x['d']=='gsm' and x['eq']:
   for cond in ['check','placebo']:
    q=x.copy();eq=x['eq']
    q['q']+='\nCheck: '+(eq if cond=='check' else ' '.join(['.']*len(enc(t,' '+eq))))
    for arm in ('N','H','K'):
     k,v=build(q,'record',arm,cond)
     if cond=='placebo':
      target=len(enc(t,v['body'].replace(q['q'],x['q']+'\nCheck: '+eq)))
      for i in range(1,128):
       u=v['body'].replace(q['q'],x['q']+'\nCheck:'+' .' *i)
       if len(enc(t,u))==target:
        v['body']=u;break
      else:raise ValueError(eq)
     yield k,v


