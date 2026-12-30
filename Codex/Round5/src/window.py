"""Diagnostic only. Windows selected retrospectively in unedited greedy V trajectories."""
from replay import *
from selection import csvout
def window(m,t,e,tag):
 d=Path('runs/window')/tag
 base=[x for x in fetch(tag,100,'V') if x['condition'] in 'HK']
 xs={x['item_id']:x for x in panel('V')};st=time.time()
 restore(m,path_for(tag,100));requests=[];meta=[]
 for i,x in enumerate(base):
  if not ev(x):continue
  v=ev(x)[0];j=v['token']
  if j>=255:continue
  g=x['g'][:j];c=x['condition'];item=xs[x['item_id']]
  repls={a:fmt(t,item,a) for a in 'HKN'}
  # Pseudo changes only record status, not its target. Match token length separately.
  repls['p']=fmt(t,item,c,'pseudo')
  for b in [c,'N','K' if c=='H' else 'H','p']:
   requests.append((repls[b]['ids']+g,None));meta.append((i,b,c,g,repls,j))
 values=probe(m,requests,10);jobs=[];desc=[]
 for (i,b,c,g,repls,j),z in zip(meta,values):
  x=base[i]
  for name,src,tok in [('read',c,z['top']),('null','N',z['top']),('restore',c,x['g'][j])]:
   if name=='restore' and b!='N':continue
   v=repls[src];pre=g+[tok]
   if tok in [151643,151645]:continue
   jobs.append(dict(ids=v['ids']+pre,limit=256-len(pre),seed=x['seed']))
   desc.append(dict(index=i,pre=pre,first=z,token=tok,before=b,after=src,op=name,position=j,span=v['span'],ids=v['ids'],matched=len(repls[b]['ids'])==len(x['ids'])))
 freeze(d/'config.json',dict(n=len(jobs),data=h(base),code=codes('window'),jobs=h(jobs),requests=len(requests),interventions=desc))
 for j,q in batches(jobs,96):
  f=d/f'{j:04}.json'
  if f.exists():continue
  ans=e.gen(q)
  for v,y in zip(ans,desc[j:]):
   x=base[y['index']]
   v.update(y);v['g']=y['pre']+v['g'];annotate(t,v)
   v.update({k:x[k] for k in ['arm','item_id','family_id','source_id','split','domain','condition','train_seed','truth','z','step','H','K','draw','prefix_source','reader']})
   v['intervention']='window';v['oldW']=x['W'];v['oldY']=x['Y'];v['token_str']=dec(t,[v['token']]).strip()
  score(m,ans)
  save(f,dict(rows=ans));log((tag,j))
 stage('window_'+tag,st)
def summary(tag):
 from effects import raw
 data=raw(Path('runs/window')/tag)
 q=group(data,lambda x:('base' if x['before']==x['condition'] else 'swap' if x['before'] in 'HK' else x['before'],x['op']))
 out=[]
 for (k,op),z in q.items():
  def summary_row(g):
   return dict(n=len(g),equal_length=sum(x['matched'] for x in g),token=mean(x['token_str']==x['z'] for x in g),W=mean(x['W']==x['z'] for x in g),source=mean(x['Y']==x['z'] for x in g),acc=mean(x['Y']==x['truth'] for x in g),valid=mean(bool(x['Y']) for x in g),retained=mean(x['Y']==x['oldY'] for x in g),mask=mean(bool(x['cut']) and x['masked']['a']==x['truth'] for x in g))
  out.append(dict(before=k,after=op,**summary_row(z)))
 print([(r['before'],r['after'],r['n'],*[round(r[k],3) for k in ['token','source','acc','mask']]) for r in out]);csvout('reports/window.csv',out)
if __name__=='__main__':
 m,t,la=setup();e=live(m,t,18)
 window(m,t,e,'Tm_50271');summary('Tm_50271')

