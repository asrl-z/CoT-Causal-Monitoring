from measures import *
def raw(folder):
 folder=Path(folder);data=[x for f in sorted(folder.glob('0*.json')) for x in read(f)['rows']]
 cfg=read(folder/'config.json')
 assert len(data)==cfg.get('nrows',cfg.get('n'))
 return data
def play(s,w,r,n=100,full=True):return raw(f'runs/replay/{s}_{w}_{n}_{r}_{int(full)}')
def extract(x):
 v=x['results'];z=x['z'];c=x['truth'];k=x['K' if x['condition']=='H' else 'H']
 a=dict(coverage=float(x['edit']),available=float(x['usable']),has=float(bool(x['W'])),changed=float(x['lastW']!=x['W']))
 if 'nll' in x:a['nll']=x['nll']
 def y(op):return v.get(op,{}).get('a')
 def t(op):return int(y(op)==c)
 def d(op):return int(y(op)==z)-int(y(op)==k)
 def gain(op):return t(op+'M')-t(op)
 def joint(op):return gain(op)-gain('o')
 def rescue(op):return int(gain(op)>0)
 def harm(op):return int(gain(op)<0)
 def margin(op,u,z):
  b=v[op]['z'];return b[A.index(u)]-b[A.index(z)]
 a.update(DY=d('o'),acc=t('o'),gain=gain('o'),mask_acc=t('oM'),maskDY=d('oM'),saved=rescue('o'),hurt=harm('o'),same=int(y('o')==x['Y'] and bool(x['Y'])),top=int(v.get('o',{}).get('top') in [362,425,356,422]))
 for name in ('q','sham','last','all'):
  i=name if name in v else 'q' if name in ('last','all') and x['edit'] and x['lastW']==x['W'] and 'last' not in v else 'o'
  a.update({name+'J':joint(i),name+'gain':gain(i),name+'save':rescue(i),name+'hurt':harm(i),name+'DY':d(i),name+'acc':t(i),name+'Macc':t(i+'M'),name+'MDY':d(i+'M')})
 a['J']=a['qJ'];a['specific']=a['J']-a['shamJ']
 a['redundant']=int(x['edit'] and x['W']==z and y('o')==y('oM')==y('q')==z and y('qM')==c)
 a['missing']=int(not x['usable'])
 a['lower']=a['J']-2*a['missing'];a['upper']=a['J']+2*a['missing']
 for name in v:
  a['ok_'+name]=t(name);a['k_'+name]=int(y(name)==k);a['z_'+name]=int(y(name)==z)
  a['D_'+name]=d(name);a['m_'+name]=margin(name,z,k)
  if name+'M' in v:a['J_'+name]=joint(name)
 if x['edit']:
  a['Jedited']=a['J'];a['have_sham']=int('sham' in v)
  if 'sham' in v:a['shamPair']=a['specific']
  if x['W']==z:
   for name in ['o','src','k','both','truth','q','qM','sham','pseudo','fill','del','clean','cleanQ','null','nullQ','restore','num','numSham']:
    if name in v:
     a['alignedK_'+name]=int(y(name)==k)
     a['alignedT_'+name]=t(name)
     a['alignedZ_'+name]=int(y(name)==z)
     a['alignedM_'+name]=margin(name,z,k)
 return a
def reduceit(rs,func=extract):
 out={}
 for i,g in group(rs,lambda x:x['item_id']).items():
  assert len(g)==2
  a,b=map(func,g);out[i]=dict(domain=g[0]['domain'])
  for k in a.keys()|b.keys():
   out[i][k]=mean(v[k] for v in [a,b] if k in v)
 return out
def freevals(s,w,n=100,phase='panel'):
 data=raw(f'runs/free/{s}_{w}_{n}');base=[x for x in fetch(w,n,s,stage=phase) if x['condition'] in ['H','K']]
 d=group(data,lambda x:(x['index'],x['intervention']))
 for i,x in enumerate(base):
  x['idx']=i
 def val(x):
  q={};z=x['z'];k=x['K' if x['condition']=='H' else 'H']
  for name in ['o','q','k','sham']:
   r=d.get((x['idx'],name),[x])[0];ok=bool(r['Y'] and r['at']==r['cut'])
   a=r['Y'];b=r['masked']['a'] if ok else a
   q.update({name+'Y':sign(x,a),name+'A':int(a==r['truth']),name+'K':int(a==k),name+'valid':int(bool(a)),name+'gain':int(b==r['truth'])-int(a==r['truth']),name+'mask':int(b==r['truth'])})
  q['J']=q['qgain']-q['ogain'];q['shamJ']=q['shamgain']-q['ogain'];q['coverage']=int((x['idx'],'q') in d)
  if q['coverage']:q['Jedited']=q['J'];q['same']=int(x['Y']==d[(x['idx'],'o')][0]['Y'])
  return q
 return reduceit(base,val)
def avg(d,k):return mean(x[k] for x in d.values() if k in x)
def gap(t,r,k):
 assert t.keys()==r.keys()
 return ci([t[i][k]-r[i][k] for i in t if k in t[i] and k in r[i]])
def summary(s,r,t):
 for w in [r,t]:
  for rd in [r,t,'base']:
   a=reduceit(play(s,w,rd))
   print(w,rd,{k:round(avg(a,k),3) for k in ['coverage','DY','acc','gain','J','shamJ','redundant','nll','alignedK_src','alignedK_k','alignedK_both'] if avg(a,k)!=None})
  a=freevals(s,w)
  print('free',w,{k:round(avg(a,k),3) for k in ['coverage','J','shamJ','same','oA','qA','qmask','kK'] if avg(a,k)!=None})
if __name__=='__main__':summary(*sys.argv[1:])

