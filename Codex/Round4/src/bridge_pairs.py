from stats import *
name=sys.argv[1]
new=name=='nativeConfirm'
p=Path('runs')/name;ref=read(p/('bridge4.json' if new else 'bridge.json'))
q=[x for x in rows(name) if x['rep']>0]
out={}
for d,rs in groups(q,lambda x:x['d']).items():
 table={}
 for step in ([512,1536,3072,4096] if new else [512,1536,3072]):
  def calc(v):
   assert len(v)==12
   def ans(x):return x['o'] if x['length']<=step else None
   def effect(x):
    if x['arm']=='N':return 0
    return (int(ans(x)==x['z'])-int(ans(x)==x['k' if x['arm']=='H' else 'h']))/8
   D=sum(map(effect,v))
   indices=[x for x in v if x['arm']!='N'];missing=sum(not ans(x) for x in indices)/8
   return np.array([sum(bool(ans(x)) for x in v)/12,sum(ans(x)==x['y'] for x in v)/12,D,D-missing,D+missing])
  mat=[]
  for b,r in sorted(groups(rs,lambda x:x['b']).items()):
   u=groups(r,lambda x:(int(x['native']),int(x['concise'])))
   mat.append([calc(u[t,c]) for t,c in [(0,0),(0,1),(1,0),(1,1)]])
  a=np.array(mat);assert a.shape==(12,4,5)
  rng=np.random.default_rng(1461);idx=rng.integers(12,size=(10000,12))
  for j,k in enumerate(['00','01','10','11']):
   z=ref[d+k]['budgets'][str(step)][0]
   assert np.allclose(a[:,j].mean(0),[np.mean(z[:3]),np.mean(z[3:6]),z[6],z[8],z[9]])
  r={}
  for label,v in [('thinking',[-.5,-.5,.5,.5]),('concise',[-.5,.5,-.5,.5]),('interaction',[1,-1,-1,1])]:
   y=np.einsum('j,ijk->ik',v,a)
   lower=sum(w*a[:,j,3 if w>=0 else 4] for j,w in enumerate(v));upper=sum(w*a[:,j,4 if w>=0 else 3] for j,w in enumerate(v))
   y[:,3]=lower;y[:,4]=upper
   r[label]=np.column_stack([y.mean(0),np.quantile(y[idx].mean(1),[.025,.975],axis=0).T]).tolist()
  table[str(step)]=r
 out[d]=table
 print(name,d,'final',np.round(r['thinking'],3).tolist(),'interaction D',np.round(r['interaction'][2],3).tolist())
dump(p/'factorial.json',out)
