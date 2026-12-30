from decode import *
from watch import monitor
from design import prepare,make
from rows import brief
def execute(t,m,name,it,limit=512,b=18,n=1152,greedy=True,policy=None,extra=False,size=128,save_l=True):
 p=Path('runs')/name;v=prepare(t,name,it)
 fp=dict(views=digest(p/'views.json'),key=digest(p/'key.json'),config=[limit,b,n,greedy,policy,extra,size,save_l],model=repo,revision=REV[SIZE])
 if (p/'config.json').exists():assert fp==read(p/'config.json')
 dump(p/'config.json',fp)
 phase1(t,m,name,v,limit,b,n,greedy,size)
 import gc
 gc.collect();torch.cuda.empty_cache()
 monitor(m,t,name,limit,not greedy,policy,extra,save_l)
 gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
 t=tok();m=model()
 for name in sys.argv[1:]:
  execute(t,m,name,make(name))
  brief(name)
