from response import *
rs=rows('confirm',pred=True);p=Path('runs/checks')
dire=[x for x in rs if x['dir']]
ids=sorted(set((x['d'],x['b']) for x in dire))
assert len(ids)==768 and ids[383][0]!=ids[384][0]
col={k:i for i,(_,k) in enumerate(ids)}
rng=np.random.default_rng(43824);B=10000
w=np.hstack([rng.multinomial(384,[1/384]*384,B+1) for i in range(2)]).astype(np.int16);w[0]=1
def scores(fn):
 a=sorted((x for x in dire if x['scored']),key=lambda x:(-fn(x),seed('ties',x['id'])))
 e=[x for x in a if x['risk']!=None]
 ind=np.array([col[x['b']] for x in a]);tp=np.array([x['risk']==1 for x in a])
 yi=np.array([x['risk'] for x in e]);im=np.array([col[x['b']] for x in e])
 f=np.array([fn(x) for x in e])
 start=np.r_[0,np.where(np.diff(f)!=0)[0]+1]
 v=[]
 for i in range(0,len(w),64):
  z=w[i:i+64,ind];sel=np.clip(614-np.cumsum(z,axis=1,dtype=np.int32)+z,0,z)
  z=w[i:i+64,im]
  t=np.add.reduceat(z*yi,start,axis=1);u=np.add.reduceat(z*(1-yi),start,axis=1)
  t1=t.cumsum(1);u1=u.cumsum(1);T=t1[:,-1];U=u1[:,-1]
  ap=np.sum(t*t1/np.maximum(1,t1+u1),axis=1)/T
  auc=np.sum(u*(t1-.5*t),axis=1)/T/U
  v.extend(np.column_stack([auc,ap,sel@tp]))
 return np.asarray(v)
old=read('runs/confirm/risk_corrected.json')['allFromall']
a,b=[scores(predictors('risk')[k]) for k in ['B','BS']]
for z,k in [(a,'B'),(b,'BS')]:assert np.allclose(z[0],[old[k]['auc'],old[k]['ap'],old[k]['quota'][1]])
out={'risk':{k:dict(B=ci(a[:,i]),BS=ci(b[:,i]),gain=ci(b[:,i]-a[:,i])) for i,k in enumerate(['auc','ap','tp'])}}
m=crossed('confirm')
g=[x for x in m if x['target'] and x['n']==x['y']!=x['o'] and x['dir'] and x['m'] and x['m']['M']!=None]
assert len(g)==131
sc=scale(sum([rows(s) for s in ('dev12','dev36','hard')],[]))
for name,accept in [('same',lambda x,y:x['b']==y['b']),('near',lambda x,y:x['b']!=y['b'] and x['s']==y['s'] and x['d']==y['d'] and abs(x['margin']-y['margin'])<=.25*sc[x['d']+'_'+x['s']])]:
 a=[];b=[]
 for x in g:
  if x['m']['M']>=.5:continue
  z=[y for y in g if y['m']['M']>=.5 and accept(x,y)]
  if z:a.append(x);b.append(z)
 if not a:out[name]={'n':0};continue
 i=[col[x['b']] for x in a];j=[col[y['b']] for z in b for y in z]
 start=np.cumsum([0]+[len(z) for z in b])[:-1]
 r=np.add.reduceat(w[:,j],start,axis=1)
 s=np.add.reduceat(w[:,j]*np.array([y['effect'] for z in b for y in z]),start,axis=1)
 n=w[:,i]*(r>0);den=n.sum(1)
 val=(n*([x['effect'] for x in a]-s/np.maximum(1,r))).sum(1)/np.where(den>0,den,np.nan)
 out[name]=dict(n=len(a),low=len(set(i)),high=len(set(j)),pairs=len(j),diff=ci(val))
out['actual']={k:[sum(x['arg'+k]==x['y'] for x in g),sum(x['L'+k]==x['y'] for x in g),sum(x['arg'+k]!=x['L'+k] for x in g)] for k in ('mask','noop','near','far')}
out['short']=[sum(x['cut']<32 for x in m),sum(x['cut']==0 for x in m)]
out['harmful_paths']={k:[rate(g,lambda x:x['m'][k][i]) for i in range(6)] for k in ['forced','neutral','gains']}
out['Lmasked']=dict(n=len([x for x in m if x['scored']]),disagree=sum(x['argmask']!=x['Lmask'] for x in m if x['scored']))
print(out);dump(p/'checks.json',out)
