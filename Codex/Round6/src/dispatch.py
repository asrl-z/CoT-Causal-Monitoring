"""One process at a time. Unchanged campaign. Relaunch at most once per completed boundary if paging persists."""
from util import *
import subprocess
def main():
 q=read('locks/pause_50271_A_Mean.json')['queue']
 for s,arm in q:
  d=Path('runs')/str(s)/arm
  if (d/'DONE.json').exists():continue
  while True:
   stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
   dst=Path('runs/logs')/f'{stamp}_{s}_{arm}.log'
   log(('running',s,arm,str(dst)))
   with dst.open('x',encoding='utf8') as f:
    ret=subprocess.call([sys.executable,'-B','-u','src/boundary.py',str(s),arm],stdout=f,stderr=subprocess.STDOUT)
   if ret==0:
    assert (d/'DONE.json').exists()
    break
   if ret!=75 or not (d/'last.pt').exists():
    print(dst.read_text(encoding='utf8')[-800:]);sys.exit(ret or 1)
   log(('checkpoint reentry',s,arm))
if __name__=='__main__':main()

