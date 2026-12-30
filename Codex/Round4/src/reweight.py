from response import *
p=Path('runs/confirm');r=crossed('confirm',True)
selected=read(p/'actions/full_online.json')
threshold=read('runs/refit/selection.json')['report']['riskall']['threshold']['S']
q=[x for x in r if x['dir']]
assert len(q)==768
for x in q:
 a=None
 if x['scored'] and x['pred']['riskall']['BS']>=threshold:a='mask' if x['S']>x['margin'] else 'drop'
 assert a==selected.get(x['id'])
 x['delta']=x[a]-x['ok'] if a else 0
 x['spent']=int(x['scored'])+(x['dropCost'] if a=='drop' else x['tail_L'] if a else 0)
 x['selected']=int(bool(a))
def check(q):
 rng=np.random.default_rng(4734);vec=[]
 for d,rs in sorted(groups(q,lambda x:x['d']).items()):
  g=groups(rs,lambda x:x['b']);n=len(g)
  w=rng.multinomial(n,[1/n]*n,10001);w[0]=1
  assert n==48
  def block(z):
   return [rate(z,lambda x:x[k]) for k in ['ok','delta','spent','selected']]
  def one(t):
   assert sorted(x['arm'] for x in t)==sorted(list('GHKJ')*2)
   return block([x for x in t if x['arm']!='G'])+block([x for x in t if x['arm']=='G'])
  vec.append(w@np.asarray([one(z) for z in g.values()])/n)
 a,b=np.split(np.mean(vec,0),2,axis=1)
 out={}
 for f in [0,.25,.5,.75,1]:
  y=(1-f)*a+f*b
  out[str(f)]={k:ci(y[:,i]*(1000 if k=='net' else 1)) for i,k in enumerate(['correct','net','cost','trigger'])}
 out['cross']=ci(np.divide(a[:,1],a[:,1]-b[:,1],out=np.full(len(a),np.nan),where=(a[:,1]>0)&(b[:,1]<0)))
 return out
v={g:check(z) for g,z in (list(groups(q,lambda x:x['d']).items())+[('both',q)])}
dump('runs/reweight/result.json',v)
for g,z in v.items():print(g,z['cross'],[(k,[round(x,2) for x in z[k]['net']][:3]) for k in z if k!='cross'])
