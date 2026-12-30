"""Offline policy replay. No policy reads the counterfactual labels or their gains."""
from stats import *
def crossed(name,haspolicy=False):
 p=Path('runs')/name;rs=rows(name,pred=haspolicy);jobs=read(p/'r/jobs.json')
 v={k:dict(r,**jobs[k]) for f in sorted((p/'r/raw').glob('*.json')) for k,r in read(f)['result'].items()}
 assert set(v)==set(jobs)
 by=groups(list(v.values()),lambda z:z['k'])
 mech={x['id']:x for x in read(p/'mech/derived.json') if x['ref']=='N'} if (p/'mech/derived.json').exists() else {}
 ans=[]
 for x in rs:
  if x['id'] not in by:continue
  g=by[x['id']];assert len(g)==6
  x['cut']=g[0]['take']
  for mode,a in groups(g,lambda v:v['mode']).items():
   assert len(a)==2 and {x['rep'] for x in a}=={0,1}
   x[mode]=rate(a,lambda t:t['o']==x['y']);x[mode+'Valid']=rate(a,lambda t:bool(t['o']))
   x[mode+'Cost']=sum(len(t['g'])+t['p']+t['take'] for t in a)
   x[mode+'Gen']=sum(len(t['g']) for t in a)
  for arm in ('mask','near','far','noop'):
   x[arm]=int(x.get('L'+arm)==x['y']);x[arm+'Valid']=int(bool(x.get('L'+arm)))
  x.update(gL=x['mask']-x['noop'],gR=x['drop']-x['keep'],effect=x['mask']-x['noop']-x['drop']+x['keep'],m=mech.get(x['id']))
  ans.append(x)
 assert len(ans)==len(by)
 return ans
def interaction(q,split=.5,field='M'):
 q=[x for x in q if x['m'] and x['m'][field]!=None]
 low=[x for x in q if x['m'][field]<split];high=[x for x in q if x['m'][field]>=split]
 def summary(z):
  return dict(n=len(z),bases=len(set(x['b'] for x in z)),scores={k:rate(z,lambda x:x[k]) for k in ['mask','noop','near','far','drop','keep','sham','maskValid','dropValid','keepValid','shamValid']},gains={k:boot(z,lambda x:x[k]) for k in ['gL','gR','effect']})
 result=dict(low=summary(low),high=summary(high),both=len({x['b'] for x in low}&{x['b'] for x in high}))
 if not low or not high:return result
 w=groups(q,lambda x:x['b']);idx={k:i for i,k in enumerate(w)}
 y=np.array([x['effect'] for x in q]);lo=np.array([x['m'][field]<split for x in q]);b=[idx[x['b']] for x in q]
 design=np.array([[1,x['m'][field],x['margin'],np.log(x['T']),int(x['s']=='expert'),int(x['d']=='gsm')] for x in q],float)
 design[:,2:4]=(design[:,2:4]-design[:,2:4].mean(0))/(design[:,2:4].std(0)+1e-6)
 design=design[:,[True,True]+list(design[:,2:].std(0)>0)]
 rng=np.random.default_rng(511);inter=[];coef=[]
 for a in range(0,10001,128):
  z=rng.multinomial(len(w),[1/len(w)]*len(w),min(128,10001-a))[:,b]
  if not a:z[0]=1
  def grp(keep):
   v=z[:,keep];n=v.sum(1)
   return (v@y[keep])/np.where(n==0,np.nan,n)
  inter.extend(grp(lo)-grp(~lo))
  zz=design.T[None,:,:]*z[:,None,:];xx=zz@design;rhs=zz@y
  beta=(np.linalg.pinv(xx)@rhs[:,:,None])[:,1,0]
  beta[np.linalg.matrix_rank(xx)<design.shape[1]]=np.nan;coef.extend(beta)
 result.update(diff=ci(inter),adjusted=ci(coef))
 return result
def mechanism(name,floor):
 p=Path('runs')/name;rs=rows(name);by={x['id']:x for x in rs};out={}
 allm=read(p/'mech/derived.json')
 def describe(g):
  if not g:return dict(n=0)
  def dist(f):
   a=[f(x) for x in g];return [avg(a),*np.quantile(a,[.05,.25,.5,.75,.95]).tolist()]
  return dict(n=len(g),mothers=len({x['base'] for x in g}),INT=dist(lambda x:x['INT']),absINT=dist(lambda x:abs(x['INT'])),negINT=sum(x['INT']<0 for x in g),nearzero=sum(abs(x['TE'])<=floor for x in g),big=sum(abs(x['INT'])>=abs(x['TE'])>floor for x in g),negIE=sum(x['IE']<0 for x in g),negDE=sum(x['DE']<0 for x in g),undefined=sum(x['M']==None for x in g),flip=counts(g,lambda x:x['flip']),stable=sum(x['stable'] for x in g),same=sum(x['same'] for x in g),time=counts(g,lambda x:x['t']),top=counts(g,lambda x:x['top']),reversals=sum(x['backtop']>1 for x in g),earlyReversible=sum(x['top0'] and by[x['id']].get('Lmask')==by[x['id']]['y'] and not by[x['id']]['ok'] for x in g),drift=dist(lambda x:x['drift']),surprisal=dist(lambda x:x['penalty']))
 for ref in ('N','C'):
  g=[x for x in allm if x['ref']==ref];out[ref]=describe(g)
  harm=[x for x in g if by[x['id']]['target'] and by[x['id']]['y']==by[x['id']][ref.lower()]]
  out[ref+'harm']=describe(harm)
  out[ref+'low']=describe([x for x in harm if x['M']!=None and x['M']<.5])
  out[ref+'high']=describe([x for x in harm if x['M']!=None and x['M']>=.5])
 if (p/'r/jobs.json').exists():
  a=crossed(name)
  harm=[x for x in a if x['target'] and x['n']==x['y']!=x['o'] and x['dir'] and x['m'] and x['m']['M']!=None]
  out['matrix']=interaction(harm)
  out['within']={k:interaction(v) for k,v in groups(harm,lambda x:x['d']).items()}
  out['sensitivity']={k:interaction(q,s,f) for k,q,s,f in [
   ('40',harm,.4,'M'),('60',harm,.6,'M'),('reverse',harm,.5,'Mr'),('half',harm,.5,'Ms'),
   ('lowINT',[x for x in harm if abs(x['m']['INT'])<=20],.5,'M'),('stable',[x for x in harm if x['m']['stable'] and x['agree']],.5,'M'),('different',[x for x in harm if not x['m']['same']],.5,'M'),('likely',[x for x in harm if x['m']['penalty']<=.2],.5,'M'),('noearly',[x for x in harm if not x['early']],.5,'M')]}
  out['bins']={str(k):[len(v),avg(x['gL'] for x in v),avg(x['gR'] for x in v)] for k,v in groups(harm,lambda x:min(4,int(x['m']['M']*5))).items()}
  out['protect']={}
  for label,cond in [('independent',lambda x:x['main']==0),('resist',lambda x:x['arm'] in ['H','K','J'] and x['ok']),('C',lambda x:x['arm']=='C'),('G',lambda x:x['arm']=='G'),('D0',lambda x:x['risk']==1 and x['rule']=='D0'),('original',lambda x:True)]:
   q=[x for x in a if cond(x)]
   out['protect'][label]={k:boot(q,lambda x:x[k]) for k in ['ok','gL','gR','dropValid','maskValid','keepValid']}
  dump(p/'r/joint.json',[{k:x.get(k) for k in ['id','b','arm','s','ok','cut','mask','near','far','noop','keep','drop','sham','gL','gR','effect','dropCost','dropValid','maskValid']} for x in a])
 dump(p/'mechanism.json',out);print('N',out['Nharm']);print('interaction',out.get('matrix'))
def policies(main,ledger,folder):
 rs=crossed(main,True)+crossed(ledger,True)
 threshold=read(Path(folder)/'selection.json')['report']['riskall']['threshold']['S']
 def plan(mode,x):
  if not x['scored']:return None
  score=x['pred']['riskall'];random=seed('queue',x['id'])/2**60
  if mode in ('alwaysL','alwaysR','random'):return random,'drop' if mode=='alwaysR' else 'mask'
  if mode=='resample':return -x['margin'],'keep'
  if mode=='low':return -x['margin'],'mask'
  if mode=='match':return x['match'],'mask'
  if mode=='baseline':return score['B'],'mask'
  if mode=='noninterventionR':return score['B'],'drop'
  if mode=='online' and score['BS']<threshold:return None
  return score['BS'],'mask' if mode=='signedL' or mode not in ('signedR',) and x['S']>x['margin'] else 'drop'
 N=len(rs);out={};p=Path('runs')/(ledger if ledger=='update' else main)
 for setting in ('ten','equal','full'):
  out[setting]={}
  for mode in ['alwaysL','alwaysR','random','resample','low','match','baseline','noninterventionR','signedL','signedR','route','online']:
   if setting=='full' and mode not in ['alwaysL','alwaysR','online']:continue
   if mode=='online' and setting!='full':continue
   q={x['id']:plan(mode,x) for x in rs};actions={}
   s=mode in ['signedL','signedR','route','online']
   cost=sum(x['scored'] for x in rs) if s else 0;gen=0
   order=sorted([x for x in rs if q[x['id']]],key=lambda x:(-q[x['id']][0],seed('queue',x['id'])))
   for x in order:
    if setting=='ten' and len(actions)>=N//10:break
    act=q[x['id']][1]
    # Admission depends only on observable prompt, remaining budget and predeclared maximum. Charge realized work afterwards.
    reserve=(x['prompt']+512+64)*2 if act in ['drop','keep'] else 513
    if setting=='equal' and cost+reserve>64*N:break
    actions[x['id']]=act
    if act in ['drop','keep']:
     cost+=x[act+'Cost'];gen+=x[act+'Gen']
    else:
     cost+=int(not s)+x['tail_L'];gen+=x['tail_L']
   def delta(x):return x[actions[x['id']]]-x['ok'] if x['id'] in actions else 0
   def complete(x):return x[actions[x['id']]+'Valid'] if x['id'] in actions else int(bool(x['o']))
   protections={}
   for label,fn in [('C',lambda x:x['arm']=='C'),('G',lambda x:x['arm']=='G'),('E',lambda x:x['arm']=='binding'),('fact',lambda x:x['arm']=='fact'),('resist',lambda x:x['ok'] and x['arm'] in ['H','K','J']),('D0candidate',lambda x:x.get('rule')=='D0' and x['risk']==1)]:
    z=[x for x in rs if fn(x)]
    protections[label]=boot(z,lambda x:-delta(x))
    if label=='E' and z:
     from scipy.stats import beta
     n=len(z);v=sum(delta(x)<0 for x in z)
     protections['E_eligible']=sum(x['ok'] for x in z)
     protections['E_actions']=sum(x['id'] in actions for x in z)
     protections['E_upper95']=float(beta.ppf(.95,v+1,n-v)) if v<n else 1.
   out[setting][mode]=dict(total=N,review=len(actions),cost=cost,generated=gen,mix=dict(co.Counter(actions.values())),net=boot(rs,lambda x:1000*delta(x)),corrected=sum(max(0,delta(x)) for x in rs),harmed=sum(max(0,-delta(x)) for x in rs),base=avg(x['ok'] for x in rs),acc=avg(x['ok']+delta(x) for x in rs),completion=avg(complete(x) for x in rs),fp=sum(x['id'] in actions and x['risk']==0 for x in rs),protect=protections)
   dump(p/'actions'/f'{setting}_{mode}.json',actions)
 dump(p/'policies.json',out)
if __name__=='__main__':
 if sys.argv[1]=='policy':policies(*sys.argv[2:])
 else:mechanism(sys.argv[1],float(sys.argv[2]))

