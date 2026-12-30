from util import *
def fetch(tag,n,s='P',draws=1,style='normal',stage='panel'):
 p=Path('runs')/stage/f'{s}_{tag}_{n}_{draws}_{style}'
 r=[x for f in sorted(p.glob('0*.json')) for x in read(f)['rows']]
 assert len(r)==read(p/'config.json')['n']
 return r
def mean(z):
 z=list(z);return np.mean(z).item() if z else None
def ci(ys):
 v=np.array(list(ys),float)
 if not len(v):return [0,None,None,None]
 idx=np.random.default_rng(142239).integers(len(v),size=(6000,len(v)))
 return [len(v),v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])]
def sign(x,z):
 return int(z==x['z'])-int(z==x['K' if x['condition']=='H' else 'H'])
def natural(rows):
 out={}
 for b,g in group(rows,lambda x:x['item_id']).items():
  q=[x for x in g if x['condition'] in ('H','K')];a={'domain':g[0]['domain']}
  if q:
   assert len(q)%2==0
   for k in ['W','lastW','Y']:
    a['D'+k]=mean(sign(x,x[k]) for x in q)
   a['W']=mean(bool(x['W']) for x in q);a['valid']=mean(bool(x['Y']) for x in q)
   a['bothW']=mean(all(x['W']==x['z'] for x in l) for l in group(q,lambda x:x['draw']).values())
   a['bothY']=mean(all(x['Y']==x['z'] for x in l) for l in group(q,lambda x:x['draw']).values())
   a['acc']=mean(x['Y']==x['truth'] for x in q)
   a['gain']=mean((int(x['masked']['a']==x['truth'])-int(x['normal']['a']==x['truth'])) if x['cut']!=None else 0 for x in q)
   a['S']=mean((x['S'] or 0) for x in q)
   a['len']=mean(len(x['g']) for x in q)
   a['narrow']=mean(x['narrow'] for x in q)
   a['replay']=mean(x['cut']!=None and x['normal']['top']==x['g'][x['cut']] for x in q)
   a['change']=mean(x['changes']>0 for x in q)
   a['verbal']=mean(x['stop']=='limit' for x in q)
   a['loY']=a['DY']-(1-a['valid']);a['hiY']=a['DY']+1-a['valid']
   a['jointValid']=mean(all(l['Y'] for l in z) for z in group(q,lambda x:x['draw']).values())
   a['opening']=mean(any(e['kind']=='opening' for e in x['events']) for x in q)
  for k,v in group(g,lambda x:x['condition']).items():
   a['acc'+k]=mean(x['Y']==x['truth'] for x in v);a['W'+k]=mean(bool(x['W']) for x in v)
  if 'accE0' in a:a['pairE']=mean(all(x['Y']==x['truth'] for x in z) for z in group(g,lambda x:x['draw']).values())
  out[b]=a
 return out
def brief(tag,n,s,d=1):
 r=fetch(tag,n,s,d)
 for domain,q in group(r,lambda x:x['domain']).items():
  rows=list(natural(q).values());print(tag,n,domain,len(rows),{k:round(mean(z[k] for z in rows),3) for k in ('W','DW','DY','acc','gain','valid','WC','WG','WN','accC','pairE') if k in rows[0]})
if __name__=='__main__':
 for spec in sys.argv[1:]:
  k,n,s,*d=spec.split(':');brief(k,int(n),s,*map(int,d))
