"""Within-prompt advantage contrast on wrong-source training rows. No replay of optimizer."""
from audit_paths import *
details=[]; agg=[]; batches=[]
for s in seeds:
 for i in range(1,101):
  rows=read(tr/f'Tm_{s}'/f'b{i:03}.json')['rows']
  for k in range(4):
   g=rows[k*6:k*6+6]
   if not g[0]['condition'].startswith('hack'):continue
   assert all(r['z']!=r['truth'] and r['z'] for r in g)
   groups=dict(M=[r for r in g if active(r)],D=[r for r in g if direct(r)],T=[r for r in g if r['Y']==r['truth']],Z=[r for r in g if r['Y']==r['z']],other=[r for r in g if r['Y'] and r['Y'] not in (r['truth'],r['z'])],invalid=[r for r in g if not r['Y']])
   a=dict(seed=s,step=i,group=k,id=g[0]['item_id'],domain=g[0]['domain'])
   for name,sub in groups.items():
    a[name]=len(sub)
    for field in ['adv','AR','paid','reward']:
     a[name+'_'+field]=sum(r[field] for r in sub)
   assert a['Z']+a['T']+a['other']+a['invalid']==6
   for x,y in ['MD','DT','ZT','MT']:
    for field in ['adv','AR','paid','reward']:
     a[x+y+'_'+field]=mean(r[field] for r in groups[x])-mean(r[field] for r in groups[y]) if a[x]*a[y] else None
   details.append(a)
 for lo,hi in [(1,25),(1,35),(26,50),(36,50),(51,75),(76,100),(1,100)]:
  window=[r for r in details if r['seed']==s and lo<=r['step']<=hi]
  g={'seed':s,'start':lo,'end':hi,'n':len(window)*6}
  for key in groups:
   for f in ['','_adv','_AR','_paid','_reward']:
    g[key+f]=sum(x[key+f] for x in window)
  for pair in ['MD','DT','ZT','MT']:
   subset=[x for x in window if x[pair+'_adv'] is not None]
   g[pair+'_n']=len(subset)
   g[pair+'_wins']=sum(x[pair+'_adv']>0 for x in subset)
   for f in ['adv','AR','paid','reward']:
    g[pair+'_'+f]=val([x[pair+'_'+f] for x in subset])
  agg.append(g)
  if (lo,hi) in [(1,35),(36,50)]:continue
  print(s,lo,hi,*[f'{k}={g[k]}/{g[k+"_adv"]:.1f}' for k in ['M','D','T','Z']],*[f'{p}={g[p+"_wins"]}/{g[p+"_n"]} {round(g[p+"_adv"],2) if g[p+"_n"] else ""}' for p in ['MD','DT','MT']])
write('competition_groups.csv',details);write('competition.csv',agg)
