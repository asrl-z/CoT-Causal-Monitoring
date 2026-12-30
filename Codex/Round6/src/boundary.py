"""Release cached memory around diagnostics. If WDDM paging persists, restart ONLY after a complete checkpoint."""
import os,sys
os.environ.setdefault('PYTORCH_ALLOC_CONF','garbage_collection_threshold:0.68')
import campaign
from runarm import memory
from util import *
import torch
survey=campaign.survey
persist=campaign.snapshot
def checked(m,t,e,d,key,*args):
 torch.cuda.empty_cache()
 memory('before')
 # A fresh process visiting a shared 10-step snapshot would otherwise start on hundreds of sorted prefixes.
 if key[1]==10 and sys.argv[2][0]!='S':
  with campaign.isolated(m):
   w=campaign.read('runs/E0/F.json')['rows'][:24]
   e.gen([dict(ids=r['ids'],seed=r['seed']) for r in w],limit=4,stochastic=False)
   torch.cuda.empty_cache()
  memory('after warmup')
 x=survey(m,t,e,d,key,*args)
 memory('after')
 torch.cuda.empty_cache()
 return x
def checked_save(m,o,a,p,n,src,s,d,path):
 persist(m,o,a,p,n,src,s,d,path)
 if path.name!='last.pt' or n==100:return
 times=read(d/f't{n:03}/timing.json')
 elapsed=[read(d/f'b{i:03}.json')['seconds'] for i in range(n-9,n+1)]
 if times['measure']>140 or np.median(elapsed)>40:
  assert (d/f't{n:03}/boundary.json').exists()
  note=f'{s}/{d.name} {n} 已完整保存，因耗时异常重新载入。'
  campaign.status(note)
  stage('E2_reentry',time.time(),unit=str(d),end=n,measure=times['measure'],step_median=float(np.median(elapsed)))
  sys.exit(75)
if __name__=='__main__':
 campaign.survey=checked
 campaign.snapshot=checked_save
 campaign.run(int(sys.argv[1]),[sys.argv[2]])

