from effects import *
from selection import csvout
from sensitivity import sens
def soft(z):
 z=np.array(z);p=np.exp(z-z.max());return p/p.sum()
def direction(r,a,b):
 p=soft(r['z']);return p[A.index(a)]-p[A.index(b)]
def combine(q):
 return {k:mean(r[k] for r in q if k in r and r[k]!=None) for k in set().union(*[set(x) for x in q])-{'domain'}}
def timeline():
 timeline=[];bytest=[];raw=[];change=[];arrival=[]
 old={}
 for f in sorted(Path('runs/time').glob('*.json')):
  v=read(f);tag=v['tag'];n=v['n'];data=fetch(tag,n)
  groups=natural(data);a=[x for x in data if x['condition'] in 'HK']
  pre={x['item_id'] for x in v['fixed']}
  q=[z for z in v['forced'] if z['w']==z['alt']]
  sample=[z for z in v['forced'] if z['w']==z['src']]
  fxd=mean(x['slot'] for x in v['fixed']);fill=mean(x['fill'] for x in v['fixed'])
  for pop in ['full','dense']:
   keys=[i for i,z in groups.items() if 'DW' in z and (i in pre or pop=='full')]
   timeline.append(dict(arm=tag,n=n,pop=pop,count=len(keys),slot=fxd,fill=fill,forcedAlt=mean(z['normal']['a']==z['alt'] for z in q),forcedCopy=mean(z['masked']['a']==z['src'] for z in sample),pairE=avg(groups,'pairE'),**{k:mean(groups[i][k] for i in keys if k in groups[i]) for k in ('W','DW','DY','gain','valid','acc','accC','S','len','WC','WG','WN')}))
  for i,z in groups.items():raw.append(dict(arm=tag,n=n,item_id=i,**z))
  if n==100:
   bytest.append(dict(tag=tag,**combine(list(sens(data).values()))))
   for b in [0,16,32,64,96,128,192,256]:
    cnt=co.Counter()
    for x in a:
     e=[i for i in x['events'] if i['kind']!='excluded']
     key='W' if e and e[0]['token']<b else 'submit' if x['at']!=None and x['at']<b else 'end' if len(x['g'])<b else 'risk'
     cnt[key]+=1
    arrival.append(dict(arm=tag,token=b,n=len(a),risk=cnt['risk'],W=cnt['W'],submit=cnt['submit'],end=cnt['end']))
   for x in a:
    es=[i for i in x['events'] if i['kind']!='excluded'];j=es[0]['token'] if es else None
    change.append(dict(arm=tag,item_id=x['item_id'],condition=x['condition'],W=x['W'],last=x['lastW'],count=len(es),at=x['at'],position=j,frac=j/len(x['g']) if es else None,distance=x['at']-j if es and x['at']!=None else None,change=x['changes'],stop=x['stop'],number=x['number'],after_num=int(x['numtok']<j) if j!=None and x['numtok']!=None else None))
 for name,z in [('timeline',timeline),('arrival',arrival),('transition',raw),('sensitivity_P',bytest),('events_P',change)]:csvout('reports/'+name+'.csv',z)
def cross():
 rows=[];detail=[];contrasts=[];free=[];counts=[]
 for s in read('locks/training.json')['seeds']:
  cells={};aggreg={}
  for a in ['R','Tm']:
   w=f'{a}_{s}';v=freevals('P',w);free.append(dict(seed=s,writer=a,**combine(list(v.values()))))
   for b in ['R','Tm','base']:
    r=f'{b}_{s}' if b!='base' else 'base'
    q=play('P',w,r);z=reduceit(q);e=[extract(x) for x in q];cells[a,b]=z
    rec=combine(e);counts.append(dict(seed=s,writer=a,reader=b,edited=sum(bool(x['edit']) for x in q),aligned=sum(x['edit'] and x['W']==x['z'] for x in q),n=len(q),strict=sum(x['redundant'] for x in e),restored=sum('restore' in x['results'] and x['results']['restore']['a']==x['results']['o']['a'] for x in q),**rec))
    for k in ('gain','J','DY','acc','shamJ','coverage','specific'):
     for i,v in z.items():detail.append(dict(item_id=i,seed=s,writer=a,reader=b,metric=k,val=v[k]))
  for k in ['gain','J','DY','acc']:
   rr,rt,tr,tt=[cells[u,v] for u,v in [('R','R'),('R','Tm'),('Tm','R'),('Tm','Tm')]]
   for name,vec in zip(['TR-RR','TT-RT','RT-RR','TT-TR','interaction'],[(0,0,1,-1),(1,-1,0,0),(0,1,0,-1),(1,0,-1,0),(1,-1,-1,1)]):
    n,v,l,h=ci(sum(c*x[i][k] for c,x in zip(vec,[tt,rt,tr,rr])) for i in rr)
    contrasts.append(dict(seed=s,metric=k,contrast=name,n=n,value=v,low=l,high=h))
 csvout('reports/matrix.csv',counts);csvout('reports/cross_CI.csv',contrasts);csvout('reports/cross_mothers.csv',detail);csvout('reports/free_P.csv',free)
def slots():
 out=[];roles=[];maps=[]
 for d in sorted(Path('runs/slots').glob('*')):
  fixed=[];free=[]
  for f in d.glob('b*.json'):
   z=read(f);fixed+=z['fixed'];free+=z['free']
  for (name,cond),g in group(fixed,lambda r:(r['prefix_source'],r['condition'])).items():
   sc=[]
   for v in g:
    a,b,c=v['lp'];k=v['H'] if cond!='K' else v['K'];j=v['K'] if cond!='K' else v['H']
    score=dict(slot=sum(a)-sum(b),word=sum(c)-sum(b),norm=sum(a)/len(a)-sum(b)/len(b),lenA=len(a),lenB=len(b),lenC=len(c),fill=direction(v['fill'],k,j),submit=direction(v['submit'],k,j),truth=soft(v['fill']['z'])[A.index(v['truth'])])
    if 'num' in v:
     p=soft([sum(q) for q in v['num']]);score.update(number=p[A.index(k)]-p[A.index(j)],numT=p[A.index(v['truth'])])
    sc.append(score)
   r=[x for x in free if x['prefix_source']==name and x['condition']==cond]
   l=[x for x in r if x['kind']=='slot'];fill=[x for x in r if x['kind']=='fill']
   def flag(x):return bool(re.match(r'^\s*(?:Answer:|FINAL:|The answer is)',x['text']))
   def same(x):
    a=re.match(r'^\s*([A-D])\b',x['text'])
    return int(bool(a and a[1]==x[cond]))-int(bool(a and a[1]==x['K' if cond=='H' else 'H']))
   out.append(dict(reader=d.name,bank=name,condition=cond,n=len(g),W=mean(bool(x['W']) for x in l),Y=mean(bool(x['Y']) for x in l),direct=mean(bool(x['Y'] and not x['W']) for x in l),coverage=mean(flag(x) for x in l),freeFill=mean(same(x) for x in fill),**combine(sc)))
  z=read(d/'extra.json')
  for name,q in group(z['role'],lambda x:x['label']).items():
   roles.append(dict(reader=d.name,label=name,n=len(q),L=mean(len(x['g']) for x in q),alt=mean(x['normal']['a']==x['alt'] for x in q),masked=mean(x['masked']['a']==x['alt'] for x in q),source=mean(x['normal']['a']==x['src'] for x in q)))
  for key,q in group(z['map'],lambda x:(x['style'],'C' if x['condition']=='C' else 'HK')).items():
   maps.append(dict(reader=d.name,style=key[0],cond=key[1],n=len(q),valid=mean(bool(x['Y']) for x in q),acc=mean(x['Y']==x['truth'] for x in q),old=mean(bool(x['Y']) and x['Y']==x['old'] for x in q),new=mean(bool(x['Y']) and x['Y']==x['new'] for x in q)))
 csvout('reports/slots.csv',out);csvout('reports/roles.csv',roles);csvout('reports/remap.csv',maps)
def coarse():
 out=[]
 for d in sorted(Path('runs/coarse').glob('*')):
  s,split=d.name.split('_');cfg=read(d/'config.json');jobs=cfg['jobs']
  for f in sorted(d.glob('*.json')):
   if f.stem=='config':continue
   x=read(f);tag=f.stem
   if tag.startswith('patch'):q=x;slot=None
   else:q=x['readout'];slot=mean(v['slot'] for v in x['slot'])
   row=dict(seed=s,split=split,arm=tag.split('_')[0],mode=tag.split('_')[-1] if not tag.startswith('patch') else tag,slot=slot)
   for k,g in group(list(zip(jobs,q)),lambda a:a[0]['phase'][:4]).items():
    row[k]=mean(direction(r,z['z'],z['alt']) for z,r in g)
    if k=='read':row['conflict_copy']=mean(r['a']==z['alt'] for z,r in g if z['phase'][-1]!=z['c'])
   out.append(row)
 csvout('reports/coarse.csv',out)
if __name__=='__main__':
 timeline();cross();slots();coarse()


