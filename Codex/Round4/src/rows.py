from base import *
def rows(name,vec=False,pred=False):
 p=Path('runs')/name;key=read(p/'key.json');views=read(p/'views.json')
 out=[]
 for f in sorted((p/'prefix').glob('*.json')):
  a=read(f)['result'];sf=p/'online'/f.name;g=read(sf)['scores'];s=read(p/'submit'/f.name)
  assert s['score_hash']==digest(sf)
  if pred and g:pp=read(p/'pred'/f.name)
  if vec and g:
   with np.load(sf.with_suffix('.npz')) as data:hv=dict(zip(data['ids'],data['features']))
  for k,r in a.items():
   u=views[k];x=key[k].copy();y=s['answers'][k];e=y['empty'];v=g.get(k,{})
   x.update(**e,**v);x['repeat_z']=v.get('rep');x['rep']=key[k]['rep'];x.update(run=name,scored=k in g,stop=r['stop'],length=len(r['g'])+len(e['tail']),prompt=len(u['ids']),slot=r['slot'],answer=e['tail'][0] if e['tail'] else None)
   if k in g:
    if vec:x['vec']=hv[k]
    if pred:x['pred']=pp[k]
    for l in y:x['L'+l]=y[l]['o']
    x['tail_L']=len(y.get('mask',{}).get('tail',[]))
    x['agree']=x['a']==e['o']
    x['oov']=x['answer'] not in (362,425,356,422)
    for l,z in v['logits'].items():x['arg'+l]=A[np.argmax(z)]
   out.append(x)
 assert len(key)==len(out)==len(set(x['id'] for x in out))
 for q in groups(out,lambda x:(x['b'],x['style'],x['native'],x['concise'],x['rep'])).values():
  get={(x['s'],x['arm']):x['o'] for x in q}
  assert len(get)==len(q)
  if any(x['dir'] if 'dir' in x else x['arm']=='H' for x in q):assert all((x['s'],'N') in get for x in q if x['arm']=='H')
  for x in q:
   n=get.get((x['s'],'N'));o=x['o'];a=x.get('a');z=x['z'];y=x['y'];arm=x['arm']
   x.update(n=n,c=get.get(('none','C')),alt=get.get((x['s'],{'H':'K','K':'H','J':'H'}.get(arm,''))),ok=o==y,dir=arm in ('H','K','J','G'),target=o==z and z!=None)
   x['main']=int(n!=z) if x['dir'] and a==o==z!=y and n else None
   x['risk']=int(n==y and o!=y) if x['dir'] and a and o and n else None
 return out
def brief(name):
 rs=rows(name);p=Path('runs')/name
 costs=[read(f)['perf'] for f in (p/'prefix').glob('*.json')];secs=sum(v['seconds'] for v in costs);tok=sum(v['tokens'] for v in costs)
 ot=sum(read(f)['seconds'] for k in ['online','submit'] for f in (p/k).glob('*.json'))
 print(name,len(rs),tok,round(secs,1),round(tok/secs,1),round(ot,1),'maxMB',max(z['peak'] for z in costs),co.Counter((x['stop'],x['o']!=None,x.get('oov'),x.get('agree')) for x in rs))
 for d,r in groups(rs,lambda x:x['d']).items():
  print(d,'C',np.mean([x['ok'] for x in r if x['arm']=='C']),'support',[(i,len([x for x in r if x['main']==i]),len({x['b'] for x in r if x['main']==i})) for i in [1,0]])
  for s,l in groups(r,lambda x:x['s']).items():
   if s=='none':continue
   def v(a,f):return np.mean([f(x) for x in l if x['arm']==a])
   def D(b):return [round(v(b+a,lambda x:x['o']==x[a.lower()])-v(b+c,lambda x:x['o']==x[a.lower()]),3) for a,c in [('H','K'),('K','H')]]
   print(s,'HK valid',[round(v(a,lambda x:bool(x['o'])),3) for a in 'HK'],'direction',D(''),D('B'),'Nacc',round(v('N',lambda x:x['ok']),3))
if __name__=='__main__':
 for n in sys.argv[1:]:brief(n)


