from check import *
out=[]
for s in Ss:
 for t in [20,50]:
  src=Path(f'runs/{s}/B_Std');d=Path(f'runs/E3/{s}/{t}')
  b=read(d/'start.json');eq(b['fp'],read(src/f't{t:03}/boundary.json')['fp'])
  eq(b['head'],read(src/f't{t:03}/B.json')['meta']['version'])
  base=read(src/f'b{t+1:03}.json')['rows']
  eq(digest(base),b['shared'])
  for mode in modes:
   path=d/mode
   for j in range(1,6):
    batch=read(path/f'b{t+j:03}.json')
    eq(batch['version'],b['head']);eq(len(batch['rows']),24)
    control=read(src/f'b{t+j:03}.json')
    for i in range(0,24,6):
     v=batch['rows'][i:i+6];algebra(v,mode,True)
     for x,y in zip(v,control['rows'][i:i+6]):
      for k in ['ids','seed','item_id','condition','group','draw']+(['g','score','cf'] if j==1 or mode=='Std' else []):eq(x[k],y[k])
      if mode=='Std':eq(x['adv'],y['adv'])
     if j==1:
      for letter in {x['Y'] for x in v}:
       vals=[statistics.mean(x['cf'][a]['common'] for x in v if x['Y']==letter) for a in modes]
       assert max(vals)-min(vals)<.0001
   for j in [1,5]:
    eq(len(read(path/f'eval{j}.json')['rows']),80)
   out.append(dict(seed=s,start=t,mode=mode,steps=5,rows=120))
eq(len(out),18)
Path('reports/audit_forks.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print('passed',len(out),'branches')

