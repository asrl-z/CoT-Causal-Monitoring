from state import *
def fixed():
 return [x for k in ['F','G'] for x in read(f'runs/E0/{k}.json')['rows']]
def current(t,e,d,key,full=True):
 v=samples(t,e,d/'N.json','Watch','N' if full else 'half',key)
 if full:v+=samples(t,e,d/'G.json','Watch','G',[key,'G'])
 return v
def refit(m,t,e,d,key,methods):
 f={};a=anchors();budget=read('locks/budget.json')['num']
 if 'A' in methods:
  f['A']=headfile(d/'A.json',m,a,None,key,'A')
  f['norm']=normonly(p0(),f['A'])
 if 'B' in methods:
  v=samples(t,e,d/'Fit.json','Fit','Fit',key,budget)
  f['B']=headfile(d/'B.json',m,a,v,key,'B')
 if 'B0' in methods:
  f['B0']=headfile(d/'B0.json',m,a,read('runs/E0/B0.json')['rows'],key,'B0')
 return f
def scored(m,r,heads):
 return dict(rows=h(r),scores=measure(m,r,heads),labels=classify(r,'Watch'))
def survey(m,t,e,d,key,methods,applied,old,change,full):
 started=time.time()
 with isolated(m):
  f=fixed();n=current(t,e,d,['N',key],full)
  t1=time.time();heads=refit(m,t,e,d,['Fit',key],methods)
  new=heads[applied] if change else old
  t2=time.time()
  heads.update(S=p0(),old=old,new=new)
  result={k:scored(m,v,heads) for k,v in {'F':f,'N':n}.items()}
  sig={k:h(v) for k,v in heads.items()}
  freeze(d/'scores.json',dict(version=sig,change=change,methods=methods,key=key,**result))
  if not (d/'timing.json').exists():save(d/'timing.json',dict(N=t1-started,fit=t2-t1,measure=time.time()-t2,when=now()))
 return new

