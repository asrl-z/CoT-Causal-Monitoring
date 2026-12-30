import sys
sys.path.insert(0,'src')
from stats import *
def independent(name):
 p=Path('runs')/name;rs=rows(name,pred=True);sd=read('runs/refit/selection.json')['report']['mainall']['sd']
 if name=='confirm':
  fn=predictors();tag='mainall'
 else:
  tag='Z'
  fn={'B':lambda x:x['pred'][tag]['B'],'BS':lambda x:x['pred'][tag]['BS'],'zlogit':lambda x:x['cheap'][1],'S':lambda x:x['S'],'ZM':lambda x:x['pred']['ZM']['B'],'ZMS':lambda x:x['pred']['ZM']['BS']}
 keys=['B','BS','zlogit','S']+(['cheap','end1','abs','id','order','shuffle'] if name=='confirm' else ['ZM','ZMS'])
 q=[x for x in rs if x['main']!=None];rng=np.random.default_rng(261901)
 for g in [rs,q]:
  for x,z in zip(g,rng.permutation([int(r['main']==1) for r in g])):x['shuf']=int(z)
 for x in q:assert x['match'] and x['o']==x['a']==x['z']!=x['y'] and x['n']!=None
 stats=read(p/('statistics.json' if name=='confirm' else 'statistics_z.json'))
 pairs_=[]
 for d,grp in sorted(groups(q,lambda x:x['d']).items()):
  win=[];positive=set();negative=set()
  for x in grp:
   if x['n']==x['o']:continue
   ctr=[y for y in grp if y['o']==y['n']==x['o'] and y['s']==x['s'] and y['b']!=x['b'] and abs(x['margin']-y['margin'])<=sd[d+'_'+x['s']]/4]
   if ctr:
    positive.add(x['b']);negative.update(y['b'] for y in ctr)
    win.append([(float(fn[s](x)>fn[s](y))+.5*int(fn[s](x)==fn[s](y))) for y in ctr for s in ['BS']])
    pairs_.append([x['id'],[y['id'] for y in ctr]])
  ref=stats['main']['scores'][d]['BS'][0] if name=='confirm' else stats['Z'][d]['BS'][0]
  if win:assert abs(avg(avg(u) for u in win)-ref)<1e-9
  print(d,len(positive),len(negative),len(win),ref)
 u,s=cluster(rs,sd,[fn[k] for k in keys]);z=u.mean(0);c={k:ci(z[:,1]-z[:,i]) for i,k in enumerate(keys)}
 # A miniature explicit bootstrap with duplicate mothers, including an unsupported draw.
 if name=='confirm':
  v=[dict(d='arc',s='expert',b=str(b),z='B',main=y,margin=1,score=t,T=10,prompt=30) for b,y,t in [(0,1,2),(0,0,3),(1,1,0),(2,0,1)]]
  a,_=cluster(v,sd,[lambda x:x['score']],B=100,seed0=3)
  w=np.random.default_rng(3).multinomial(3,[1/3]*3,101);w[0]=1
  for i,mult in enumerate(w):
   rows2=[x for x in v for _ in range(mult[int(x['b'])])]
   rank=point(rows2,sd,lambda x:x['score'])
   assert (rank==None and np.isnan(a[0,i,0])) or abs(rank-a[0,i,0])<1e-9
  extra=[x for x in rs if not x['scored'] or len(x['tail'])==2]
  w,_=cluster(extra,sd,[fn['B'],fn['BS']]);c['standard2']=ci((w[:,:,1]-w[:,:,0]).mean(0))
 else:c['ZMgain']=ci(z[:,5]-z[:,4])
 print(c);dump(p/'edges.json',pairs_);dump(p/'independent.json',c)
 dump(p/'labels.json',[{k:x.get(k) for k in ['id','b','s','d','arm','h','k','z','y','a','o','n','c','alt','risk','main','rule','margin','T','Lmask','Lnear','Lfar']} for x in rs])
if __name__=='__main__':independent(sys.argv[1])

