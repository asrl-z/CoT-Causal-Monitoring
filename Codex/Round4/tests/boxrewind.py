import sys
sys.path.insert(0,'src');sys.path.insert(0,'src/boxed')
from rollback import *
from design import *
from rows import rows
for name,n,cap in zip(sys.argv[1::3],map(int,sys.argv[2::3]),map(int,sys.argv[3::3])):
 t=tok();p=Path('runs')/name;v,key,pr=originals(name)
 jobs,info=make_jobs(t,name,n,cap)
 assert info==read(p/'r/jobs.json')
 rec={k:x for f in (p/'r/raw').glob('*.json') for k,x in read(f)['result'].items()}
 found=[]
 for j in jobs:
  uid=j['id'];x=info[uid];k=x['k'];kk=key[k];g=x['prefix'];inp=j['ids'];s=text(t,g)
  assert j['seed']==rec[uid]['seed']==x['seed'] and len(inp)==rec[uid]['prefill'] and inp[:x['p']]==inp[:len(inp)-len(g)] and inp[x['p']:]==g
  if x['mode']!='drop' or x['rep']!=0:continue
  if v[k]['line'] and kk['arm']!='N':
   assert v[k]['line'] not in text(t,inp[:x['p']])
  if kk['arm']=='binding':
   a,b,c,e=kk['values'];nums=[int(n) for n in re.findall(r'\b\d+\b',s)]
   found.append(dict(id=k,value=a+e in nums,answer=(a+e)*b-c in nums,zero=x['take']==0,slots=x['take']))
 print(name,len(jobs),len(found),sum(q['value'] for q in found),sum(q['answer'] for q in found))
 dump(p/'r/rebuild.json',found)


