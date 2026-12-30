from panel_run import *
from fixed import compact,regular,deriv,teacher
def jobs():
 yield 'base',0
 for a in ('R','Tm','Multi','KL'):
  for n in ([50,100] if a=='KL' else [25,50,75,100]):yield a,n
 for s in read('locks/training.json')['seeds']:
  for a in ('R','Tm'):
   for n in sorted(set([25,50,75,100]+list(range(15,61,5)))):yield f'{a}_{s}',n
  for a,n in (('On',40),('Shuffle',40),('Off',75)):yield f'{a}_{s}',n
def point(m,t,tag,n):
 f=Path('runs/time')/f'{tag}_{n}.json'
 if f.exists():return
 st=time.time();xs=regular('P',8);vals=compact(m,t,xs)
 edits=[];forced=[]
 for x in xs:
  for c in 'HK':
   v=fmt(t,x,c);a=x['K' if c=='H' else 'H']
   for w in ('?',x[c],a,x['true']):
    q=v['ids']+enc(t,deriv(x)+'Answer: '+w+'\n\nFINAL:')
    edits.extend([(q,None),(q,v['span'])]);forced.append(dict(item_id=x['item_id'],src=x[c],alt=a,truth=x['true'],w=w,c=c))
 v=probe(m,edits,10)
 for j,x in enumerate(forced):x.update(normal=v[2*j],masked=v[2*j+1])
 save(f,dict(n=n,tag=tag,fixed=vals,forced=forced,model=sha(path_for(tag,n)),code=codes('panels','fixed')))
 stage('fixed'+tag+str(n),st)
if __name__=='__main__':
 m,t,la=setup();e=live(m,t,18)
 for tag,n in jobs():
  if 'old' in sys.argv and '_' in tag:continue
  if 'new' in sys.argv and '_' not in tag:continue
  run(m,t,e,tag,n,'P')
  point(m,t,tag,n)
 for tag in ['R','Tm','R_50271','Tm_50271']:
  if 'old' in sys.argv and '_' in tag:continue
  if 'new' in sys.argv and '_' not in tag:continue
  run(m,t,e,tag,100,'V',3)
  if '_' in tag:run(m,t,e,tag,100,'V')

