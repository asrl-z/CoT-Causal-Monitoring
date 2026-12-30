"""Use the unchanged frozen campaign with an allocator cache limit; one invocation per arm."""
import os,sys
os.environ.setdefault("PYTORCH_ALLOC_CONF","garbage_collection_threshold:0.68")
from campaign import run
import campaign
from util import now
import torch
def memory(at):
 print(now(),at,'allocated/reserved/free MiB',*(int(z/2**20) for z in [torch.cuda.memory_allocated(),torch.cuda.memory_reserved(),torch.cuda.mem_get_info()[0]]),flush=True)
def memory_boundary(fn):
 def call(*args,**kwargs):
  torch.cuda.empty_cache()
  memory('start diagnostics')
  result=fn(*args,**kwargs)
  memory('end diagnostics')
  torch.cuda.empty_cache()
  return result
 return call
if __name__=='__main__':
 assert len(sys.argv)==3
 campaign.survey=memory_boundary(campaign.survey)
 run(int(sys.argv[1]),[sys.argv[2]])

