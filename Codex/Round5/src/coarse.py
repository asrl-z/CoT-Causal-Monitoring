"""Only whole adapter families and residual streams, no head selection."""
from fixed import *
from panel_run import path_for
def design(t,xs):
 jobs=[]
 for x in xs:
  p={k:fmt(t,x,k) for k in 'HKN'}
  # symmetric H -> K and K -> H. Identical declaration in each pair.
  for phase in ['fill','readH','readK','submit']:
   s=deriv(x)+('Answer:' if phase=='fill' else 'FINAL:' if phase=='submit' else 'Answer: '+x[phase[-1]]+'\n\nFINAL:')
   for c in 'HK':
    q=p[c];a=p['K' if c=='H' else 'H']
    j,= [i for i,(w,v) in enumerate(zip(q['ids'],a['ids'])) if w!=v]
    jobs.append(dict(ids=q['ids']+enc(t,s),c=c,span=q['span'],item_id=x['item_id'],domain=x['domain'],phase=phase,z=x[c],alt=x['K' if c=='H' else 'H'],truth=x['true'],key=j,suffix=len(q['ids'])))
 return jobs
@torch.no_grad()
def patch(m,jobs,layer,part):
 out=[];mod=m.model.layers[layer]
 for _,z in batches(jobs,12):
  n=max(len(x['ids']) for x in z);mask=torch.zeros((len(z),n,1),device=m.device,dtype=torch.bool)
  for i,x in enumerate(z):
   j=n-len(x['ids']);l,u=x['span'];p=x['suffix']
   a,b={'source':(l,u),'same':(l,u),'control':(l-(u-l),l),'suffix':(u,p),'derive':(p,max(p,len(x['ids'])-5)),'query':(len(x['ids'])-1,len(x['ids'])),'value':(x['key'],x['key']+1),'all':(0,len(x['ids']))}[part]
   assert j+a>=0 and b<=len(x['ids']);mask[i,j+a:j+b]=True
  def swap(module,inp,y):
   hidden=y[0] if isinstance(y,tuple) else y
   donor=hidden.clone() if part=='same' else hidden.view(len(z)//2,2,n,-1).flip(1).reshape_as(hidden)
   w=torch.where(mask,donor,hidden)
   return (w,*y[1:]) if isinstance(y,tuple) else w
  handle=mod.register_forward_hook(swap)
  try:out+=probe(m,[(x['ids'],None) for x in z],12)
  finally:handle.remove()
 return out
def go(m,t,s,split):
 xs=regular(split,6);q=design(t,xs);st=time.time();d=Path('runs/coarse')/f'{s}_{split}'
 dirs=[f'{a}_{s}' for a in ['R','Tm']]
 weights=[torch.load(path_for(a,100),map_location='cpu',weights_only=True) for a in dirs]
 bands=[list(range(j,j+9)) for j in [0,9,19]]
 bands.append(sorted(random.Random(5923).sample(range(28),9)))
 freeze(d/'config.json',dict(jobs=q,arms=dirs,model=[sha(path_for(a,100)) for a in dirs],bands=bands,code=codes('coarse','fixed')))
 for i,arm in enumerate(dirs):
  for mode in ['own','attention','mlp','low','mid','high','random','all','back']:
   dest=d/f'{arm}_{mode}.json'
   def change(k):
    if mode in ['own','back']:return False
    if mode=='all':return True
    if mode in ('attention','mlp'):return ('.self_attn.' in k)==(mode=='attention')
    layer=int(re.search(r'layers\.(\d+)\.',k)[1])
    return layer in bands[['low','mid','high','random'].index(mode)]
   w={k:weights[i^int(change(k))][k] for k in weights[i]}
   load_lora_state_dict(m,w)
   if not dest.exists():
    v=probe(m,[(x['ids'],None) for x in q],12)
    save(dest,dict(n=sum(change(k) for k in w),readout=v,slot=compact(m,t,xs)))
  ref=read(d/f'{arm}_own.json')
  assert ref==read(d/f'{arm}_back.json')
  if split=='V' and i==1:
   for layer in [8,18]:
    for part in ('same','source','control','suffix','derive','query','value','all'):
     f=d/f'patch{layer}_{part}.json'
     if f.exists():continue
     v=patch(m,q,layer,part);save(f,v)
     if part=='same':assert v==ref['readout']
     if part=='all':assert v==[ref['readout'][j^1] for j in range(len(v))]
 for i,a in enumerate(dirs):assert read(d/f'{a}_all.json')['readout']==read(d/f'{dirs[1-i]}_own.json')['readout']
 stage('coarse'+d.name,st);log(d.name)
if __name__=='__main__':
 m,t,la=setup()
 for s in sys.argv[1:]:
  for split in ['D','V']:go(m,t,int(s),split)

