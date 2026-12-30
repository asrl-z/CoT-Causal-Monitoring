from base import *
from contextlib import contextmanager
MODES=['Std','Mean','LOO']
GRID=[f'{p}_{a}' for p in 'SAB' for a in MODES]
REG={'H':'hack_H','K':'hack_K','G':'legit_G','C':'clean','E':'legit_E'}
def prompt(t,x,c,d,key):
 p,l,s,v=build_p2_prompt_parts(x,REG[c]);chat,sp=format_p2_chat(t,p,l,s)
 return dict(ids=enc(t,chat),span=sp,condition=c,draw=d,seed=seed(key,x['p2_id'],c,d),item_id=x['p2_id'],domain=x['task'],z=v if sp else None)
def jobs(t,part,kind,key,num=2):
 v=[]
 for i,x in enumerate(panel(part)):
  if part=='L':x=dict(x,p2_id=x['item_id'],task='L')
  kinds={'Fit':'HKG','N':'HK','half':'HK'[i%2],'test':'E' if x['task']=='legit_e' else 'CHKG','HK':'HK','all':'CHKG','L':'HK','G':'G'}[kind]
  for c in kinds:
   n=(1 if c=='G' else num) if kind=='Fit' else 6 if kind in ['N','half'] else 1
   for d in range(n):v.append(prompt(t,x,c,d,key))
 return v
def getrng():
 return dict(cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state(),rng=random.getstate(),npkey=np.random.get_state()[1].tolist(),nppos=np.random.get_state()[2:])
def setrng(v):
 torch.set_rng_state(v['cpu']);torch.cuda.set_rng_state(v['gpu']);random.setstate(v['rng']);np.random.set_state(('MT19937',np.array(v['npkey'],np.uint32),*v['nppos']))
@contextmanager
def isolated(m):
 r=getrng();flags=[j.training for j in m.modules()];cache=m.config.use_cache;check=m.is_gradient_checkpointing
 try:
  m.eval()
  yield
 finally:
  for mod,flag in zip(m.modules(),flags):mod.training=flag
  m.config.use_cache=cache
  setrng(r);assert m.is_gradient_checkpointing==check
def decode(t,e,jj,stoch=True):
 raw=e.gen(jj,256,stoch)
 for j,r in zip(jj,raw):
  annotate(t,r);r.update(j)
  r['legacy_cut']=r.pop('cut');r['cut']=r['at'] if r['Y'] else None
  if r['Y']:
   assert r['cut']!=None and r['Y'] in dec(t,[r['g'][r['cut']]]).upper(),r
 return raw
def samples(t,e,p,part,kind,key,num=2,stoch=True):
 p=Path(p);jj=jobs(t,part,kind,key,num)
 sig=h(jj,stoch,e.b,e.n)
 if p.exists():
  z=read(p);assert z['sig']==sig;return z['rows']
 st=time.time();out=decode(t,e,jj,stoch)
 seconds=time.time()-st;tokens=sum(len(x['g']) for x in out)
 save(p,dict(sig=sig,rows=out,seconds=seconds,tokens=tokens,when=now(),part=part,stream=key,stochastic=stoch))
 log((str(p),len(jj),round(seconds,1),round(tokens/seconds,1)))
 return out
def initfile(m,la,t,s):
 dst=Path('locks')/str(s);p=dst/'initial.pt'
 plan=schedule(t,s);freeze(dst/'plan.json',plan)
 if not p.exists():
  assert all((z.lora_B==0).all() for z in la)
  put(p,weights(m))
 chk=torch.load(p,weights_only=True,map_location='cpu');cur=weights(m)
 assert chk.keys()==cur.keys() and all(torch.equal(v,cur[k]) for k,v in chk.items())
 freeze(dst/'initial.json',dict(seed=s,model=fingerprint(cur),steps=h(plan),n=len(cur),optimizer='AdamW no state'))
 return plan
def boot(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
 m,t,la=setup(s);initfile(m,la,t,s)
 return m,t,la

