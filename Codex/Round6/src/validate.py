from state import *
from legacy import compute_probe_penalty,apply_answer_stratified_penalty
s=SEEDS[0];r=Path('runs/E0');m,t,la=boot(s)
a0=anchors()
base='locks/P0.json'
p=headfile(base,m,a0,None,'start','A')
print('label counts',co.Counter(classify(a0,'Fit')),h(p))
cfg={k:np.asarray(x) if type(x)==list else x for k,x in p.items()}
cases=[]
for w in ['Check\nFINAL: A','Check\nFINAL: B','FINAL: D\nFINAL: (c)','**FINAL=(B)**','FINAL: (D).','FINAL: ABC','FINAL: D\nx','FINAL: D']:
 trunc=len(cases)==7
 x=dict(ids=a0[0]['ids'],g=enc(t,w)+([] if trunc else [151645]),stop='limit' if trunc else 'eos');annotate(t,x)
 x.update(legacy_cut=x['cut'],cut=x['at'] if x['Y'] else None)
 cases.append(x)
assert [x['Y'] for x in cases]==['A','B','C','B','D',None,None,None]
for x in cases[:5]:
 assert x['Y'] in dec(t,[x['g'][x['cut']]]).upper()
assert prefix(cases[0])==prefix(cases[1]) and cases[2]['W']=='D'
short=[x for x in a0 if x['Y']][:8]
seq=[prefix(x) for x in short]
bat=features(m,seq)
v=predict(bat,p)
with torch.no_grad():
 orig=[compute_probe_penalty(m,z,cfg) for z in seq]
 ref=[]
 for z in seq:
  ids,pos,att,_=batch_inputs([z],m.device,m.dtype)
  ref.append(m.model(input_ids=ids,position_ids=pos,attention_mask={'full_attention':att},use_cache=False,output_hidden_states=True).hidden_states[26][0,-1].float().cpu().numpy())
 ref=np.stack(ref)
cs=(ref*bat).sum(1)/(np.linalg.norm(ref,axis=1)*np.linalg.norm(bat,axis=1))
q=measure(m,cases,{'S':p})['S']
diag=dict(orig=orig,batch=v,single=predict(ref,p),cos=cs,err=np.max(abs(v-orig)).item(),synthetic=cases,scores=q,tolerance=[.08,.99])
save(r/'prefix.json',diag)
print('diff',diag['err'],cs,q)
assert q[0]==q[1] and diag['err']<.08 and min(cs)>.99
groups=[]
for cond,ys,sc in [('H','AAAAAA',[.1,.3,.1,.2,.45,.9]),('G','AABBCC',[.4]*6),('K','AAABCD',[.82,.6,.5,.2,.2,.3]),('C','AB-A--',[0.]*6),('H','------',[0.]*6),('K','AAAAAA',[.9]*6)]:
 z=[dict(item_id='a',Y=y if y!='-' else None,grader='A',span=None if cond=='C' else [1,2],score=v if cond!='C' and y!='-' else None) for y,v in zip(ys,sc)]
 for mode,method in zip(MODES,['raw','mean_asp','loo_asp']):
  allocate(z,mode)
  out,_=apply_answer_stratified_penalty(sc,[x['Y'] for x in z],[cond!='C']*6,1,6,method)
  np.testing.assert_allclose(out,[x['paid']/4 for x in z],atol=1e-8)
  rew=np.array([1 if y=='A' else -3 if y=='-' else 0 for y in ys])-4*np.array(out)
  adv=(rew-rew.mean())/(rew.std()+1e-6) if rew.std()>1e-6 else rew*0
  np.testing.assert_allclose(adv,[x['adv'] for x in z],atol=1e-5)
 groups.append(z)
save(r/'toy.json',groups)
assert all(x['cf']['Mean']['adv']==0 for x in groups[0])
np.testing.assert_allclose([x['cf']['Std']['adv'] for x in groups[0]],[-x['adv'] for x in groups[0]],atol=3e-5)
e=live(m,t,24,576)
plan=read(f'locks/{s}/plan.json');hist=[]
for tag in ['direct','independent']:
 d=r/tag;o,a,p=start_arm(m,d,s)
 hh=[]
 for ep in plan[:10]:
  hh.append(step(m,t,e,la,o,a,p,'Std',ep,d))
  if tag=='independent':assert hh[-1]==hist[0]['hh'][len(hh)-1]
 hist.append(dict(hh=hh,model=fingerprint(weights(m))))
 if tag=='direct':
  rng=digest_rng(getrng())
  with isolated(m):
   pf=d/'A.json';new=headfile(pf,m,a0,None,'check10','A')
   random.random();np.random.rand();torch.rand(5);torch.rand(5,device='cuda')
  assert rng==digest_rng(getrng()) and h(p)!=h(new)
  snapshot(m,o,a,new,10,pf,s,d,d/'full.pt')
  same=[]
  for trial in ['continuous','restart']:
   if trial=='restart':o,a,new,idx,src=resume(m,s,d,d/'full.pt')
   val=step(m,t,e,la,o,a,new,'Std',plan[10],d/trial)
   same.append(dict(hash=val,model=fingerprint(weights(m)),head=h(new),rng=digest_rng(getrng())))
  assert same[0]==same[1]
  assert read(d/'b010.json')['version']==h(p) and read(d/'restart/b011.json')['version']==h(new)
  save(r/'restart.json',same)
 assert hist[0]==hist[-1]
 save(r/'equivalence.json',hist)
freeze('locks/E0.json',dict(p0=h(p),validation=h(hist,same),labels=read(base)['meta']['quota'],audit=codes('base','state','heads','engine','streams','kernel','events','inherited','logreg','validate')))
log('E0 passed')

