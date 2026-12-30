from run import *
from mech import offline,compute
from rollback import run_r
if __name__=='__main__':
 m=model();t=tok()
 offline(t,m,'dev12',12);compute('dev12');torch.cuda.empty_cache()
 run_r(t,m,'dev12',6,512)
