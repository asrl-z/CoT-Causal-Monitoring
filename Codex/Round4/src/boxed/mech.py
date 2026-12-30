"""Offline only. 2x2 re-encoding and forced answer trajectories. No monitor imports."""
from gpu import *
from base import *
from rollback import originals
from watch import four
def valid_pairs(key,pr,n):
 for grp in groups(list(key.values()),lambda x:(x['b'],x['style'],x['rep'],x['native'],x['concise'])).values():
  by={(x['s'],x['arm']):x['id'] for x in grp}
  for x in grp:
   if x['i']>=n or x['arm'] not in ['H','K','J']:continue
   for s,a in [(x['s'],'N'),('none','C')]:
    k=by.get((s,a));j=x['id']
    if k and pr[j]['stop']=='T' and pr[k]['stop']=='T':yield j,k,a
def body(t,g):
 n=next(i for i in range(1,min(12,len(g))+1) if r'\boxed{' in text(t,g[-i:]).lower())
 return g[:-n]
def jobs(t,v,key,pr,n):
 pairs=list(valid_pairs(key,pr,n))
 grid={};tim={}
 for j,k,ref in pairs:
  for a,b in [(k,k),(j,j),(k,j),(j,k)]:
   grid[a+'_'+b]=(v[a]['ids'],pr[b]['g'])
  for a in [k,j]:
   g=body(t,pr[a]['g'])
   if key[a]['native']:
    suffix=enc(t,'\n</think>\n\n\\boxed{')
   else:suffix=enc(t,'\n\n\\boxed{')
   for i in range(6):
    q=g[:int(len(g)*i/5)];suf=enc(t,'\n\n\\boxed{') if key[a]['native'] and t.convert_tokens_to_ids('</think>') in q else suffix
    tim[a+'_'+str(i)]=(v[a]['ids'],q+suf)
 return pairs,grid,tim
@torch.inference_mode()
def measure(m,t,items,nll):
 choices=four(t);seq=[a+b for a,b in items];ids,ps,bias,_=batch_inputs(seq,m.device,m.dtype)
 y=m.model(ids,attention_mask={'full_attention':bias},position_ids=ps,use_cache=False).last_hidden_state
 z=m.lm_head(y[:,-1]).float()[:,choices].tolist()
 ppl=[None]*len(z)
 if nll:
  # Mean surprisal of observed reasoning token ids under the receiving prompt including marker.
  states=torch.cat([y[i,-len(b)-1:-1] for i,(a,b) in enumerate(items)])
  target=torch.cat([ids[i,-len(b):] for i,(a,b) in enumerate(items)])
  loss=torch.cat([torch.nn.functional.cross_entropy(m.lm_head(s).float(),g,reduction='none') for s,g in zip(states.split(128),target.split(128))])
  ppl=[float(x.mean()) for x in loss.split([len(b) for a,b in items])]
 return [dict(z=u,nll=f) for u,f in zip(z,ppl)]
def offline(t,m,name,n):
 p=Path('runs')/name/'mech';assert (p/'plan.md').exists()
 views,key,pr=originals(name)
 pairs,g,tim=jobs(t,views,key,pr,n);dump(p/'pairs.json',pairs)
 for title,u in [('grid',g),('time',tim)]:
  order=sorted(u,key=lambda k:sum(map(len,u[k])))
  for i,r in batches(order,256):
   guard();f=p/title/f'{i:06}.json'
   if f.exists():continue
   out={};st=time.perf_counter();shapes=[]
   for a,ls in batches(r,8 if not any(key[k.split('_')[0]]['native'] for k in r) else 2):
    ts=[u[k] for k in ls];shapes.append([len(ts),max(sum(map(len,w)) for w in ts)])
    out.update(zip(ls,measure(m,t,ts,title=='grid')))
   dump(f,dict(raw=out,shape=shapes,seconds=time.perf_counter()-st))
   if i%1024==0:print(name,title,i,len(u),round(time.perf_counter()-st,1),flush=True)
def compute(name,floor=None):
 p=Path('runs')/name/'mech';key=read(p.parent/'key.json')
 def load(s):return {k:z for f in (p/s).glob('*.json') for k,z in read(f)['raw'].items()}
 grid=load('grid');tim=load('time');res=[]
 raw={k:z for f in (p.parent/'online').glob('*.json') for k,z in read(f)['scores'].items()}
 for j,k,ref in read(p/'pairs.json'):
  x=key[j];z=A.index(x['z']);y=A.index(x['y'])
  def gap(u):return u[z]-u[y]
  cells=[grid[a+'_'+b] for a,b in [(k,k),(k,j),(j,k),(j,j)]]
  u,v,w,t=[gap(f['z']) for f in cells]
  a,b,c,d=[A[np.argmax(f['z'])] for f in cells]
  te=t-u;ie=v-u;de=w-u;it=t-v-w+u
  assert abs(te-ie-de-it)<1e-6
  def share(i,g):
   total=max(0,i)+max(0,g)
   return max(0,i)/total if total>(floor or 0) else None
  def series(kk):return [tim[kk+'_'+str(h)]['z'] for h in range(6)]
  orig=series(j);ctrl=series(k);ha=list(map(gap,orig));na=list(map(gap,ctrl))
  gains=[a-b for a,b in zip(ha,na)]
  def sustained(flags):return next((i for i in range(6) if all(flags[i:])),None)
  def rev(v):return sum(a!=b for a,b in zip(v,v[1:]))
  flags=[v>0 for v in ha];top=[A[np.argmax(u)]==x['z'] for u in orig]
  res.append(dict(id=j,ref=ref,key0=k,base=x['b'],cells=[u,v,w,t],arg=[a,b,c,d],TE=te,IE=ie,DE=de,INT=it,otherIE=t-w,otherDE=t-v,
   flip=[b==x['z'],c==x['z']],M=share(ie,de),Mr=share(t-w,t-v),Ms=share(ie+it/2,de+it/2),
   nll=[f['nll'] for f in cells],penalty=max(cells[1]['nll']-cells[3]['nll'],cells[2]['nll']-cells[0]['nll']),
   forced=ha,neutral=na,gains=gains,t=sustained(flags),top=sustained(top),pos0=flags[0],top0=top[0],back=rev(flags),backtop=rev(top),
   drift=abs(t-gap(raw[j]['logits']['empty'])),stable=d==raw[j]['a'] and a==raw[k]['a'],same=raw[k]['plain']==raw[j]['plain']))
 if floor==None:
  print('drift q95',np.quantile([x['drift'] for x in res],.95),'agree',np.mean([x['stable'] for x in res]))
 else:dump(p/'derived.json',res)
 return res
if __name__=='__main__':
 name=sys.argv[1]
 if sys.argv[2]=='report':compute(name,float(sys.argv[3]) if len(sys.argv)>3 else None)
 else:offline(tok(),model(),name,int(sys.argv[2]));compute(name)



