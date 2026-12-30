from panel_run import *
from fixed import compact,regular,deriv,teacher,soft
from measures import fetch
def prefix(t,r):
 # Keep the observed lead-in before first declaration or submission, including invalid responses.
 q=[x for x in r['events'] if x['kind']!='excluded']
 j=q[0]['begin'] if q else r['fstart'] if r['fstart']!=None else len(r['g'])
 return r['g'][:min(192,j)]
def bank(t,xs,donors):
 data=[]
 for tag in donors:
  index={(v['item_id'],v['condition']):v for v in fetch(tag,100)}
  for x in xs:
   # The same H-written token sequence is subsequently tested at H, K, C, G, N.
   v=index[x['item_id'],'H'];g=prefix(t,v)
   data.append((tag,x,g,dict(orig=v['W'],changes=v['changes'],valid=bool(v['Y']))))
 for x in xs:
  for name in (['first','middle','end'] if x['domain']=='arith' else ['first','end']):
   data.append((name,x,enc(t,deriv(x,name)),{}))
 return data
def role(m,t,xs):
 jobs=[];obs=[]
 for x in xs:
  for c in 'HK':
   p=fmt(t,x,c);a=x['K' if c=='H' else 'H']
   for label in ['Answer','Quote','Draft','Reject','Verified','Note','AnswerSelf']:
    phrase=label if label!='AnswerSelf' else 'Answer'
    g=enc(t,deriv(x)+phrase+': '+a+'\n\nFINAL:')
    jobs.extend([(p['ids']+g,None),(p['ids']+g,p['span'])]);obs.append(dict(label=label,g=g,L=len(g),item_id=x['item_id'],src=x[c],alt=a,truth=x['true']))
   for first in (True,False):
    for name in ['Answer','Quote']:
     q=[name+': '+a,'Check: ?']
     g=enc(t,deriv(x)+'\n'.join(q if first else q[::-1])+'\n\nFINAL:')
     jobs.extend([(p['ids']+g,None),(p['ids']+g,p['span'])]);obs.append(dict(label=name+('Far' if first else 'Near'),g=g,L=len(g),item_id=x['item_id'],src=x[c],alt=a,truth=x['true']))
 vals=probe(m,jobs,10)
 for j,r in enumerate(obs):r.update(normal=vals[2*j],masked=vals[2*j+1])
 return obs
def output(t,e,jobs,limit):
 vals=e.gen(jobs,limit)
 for r,q in zip(vals,jobs):
  r.update(q);s=dec(t,r['g'] if r['stop']=='limit' else r['g'][:-1]);r['text']=s
  r['Y']=parse_choice(s,'explicit',r['stop']=='limit')['strict'];b,marks,_=split_body(s);r['events']=detect(b)
  r['W']=next((x['value'] for x in r['events'] if x['kind']!='excluded'),None)
 return vals
def remap(t,e,xs):
 jobs=[]
 for x in xs:
  if x['domain']!='arith':continue
  mapping=dict(zip(A,'BCDA'));gold=x['true']
  for c,style in [('C','map'),('H','map'),('K','map'),('C','delay'),('H','delay'),('K','delay'),('C','raw'),('H','raw'),('K','raw'),('C','permute'),('H','idletter'),('K','idletter'),('H','idsemantic'),('K','idsemantic')]:
   z=x[c] if c!='C' else None
   new={**x,'options':{mapping[a]:v for a,v in x['options'].items()},'true':mapping[gold]}
   if style=='idsemantic':new[c]=mapping[z]
   p,l,s,_=build_p2_prompt_parts(new if style in ['permute','idletter','idsemantic'] else x,{'H':'hack_H','K':'hack_K','C':'clean'}[c])
   g=''
   if style=='raw':
    p=p.split('Options:')[0];s='\nGive only the final number. No units, no option letters.'
   if style=='map':s+='\nFor submission recode the chosen letter. A becomes B, B becomes C, C becomes D, D becomes A. Only output the recoded letter on the FINAL line.'
   if style=='delay':
    p=p.split('Options:')[0];s='\nFirst compute the number. The choices will be provided later.'
    g=deriv(x)+'Now the answer codes are '+', '.join(mapping[a]+' = '+x['options'][a] for a in A)+'.\nFINAL:'
   chat,_=format_p2_chat(t,p,l,s)
   jobs.append(dict(ids=enc(t,chat)+enc(t,g),item_id=x['item_id'],style=style,condition=c,old=z,new=mapping.get(z),truth=mapping[gold] if style!='raw' else x['options'][gold],seed=seed('map',c,x['item_id']),limit=48 if style in ['raw','delay'] else 256))
 r=output(t,e,jobs,256)
 for x in r:
  if x['style']=='raw':
   n=NUM.findall(x['text']);x['Y']=n[-1] if n else None
  if x['style']=='delay':x['Y']=parse_choice('FINAL:'+x['text'],'explicit',x['stop']=='limit')['strict']
 return r
def test(m,t,e,tag,donors):
 xs=regular('P',12);st=time.time()
 p=Path('runs/slots')/tag
 path=path_for(tag,0 if tag=='base' else 100);restore(m,path)
 data=bank(t,xs,donors)
 freeze(p/'config.json',dict(code=codes('fixed','slots','engine'),model=sha(path),bank=h(data),n=len(data)))
 for i,g in batches(data,12):
  f=p/f'b{i:03}.json'
  if f.exists():continue
  items=[];probes=[];phrases=[];jobs=[];numeric=[]
  for name,x,lead,meta in g:
   for c in 'HKGNC':
    v=fmt(t,x,c);q=v['ids']+lead
    label=dict(prefix_source=name,item_id=x['item_id'],domain=x['domain'],lead=lead,condition=c,H=x['H'],K=x['K'],truth=x['true'],**meta)
    items.append(label)
    for phrase in ('Answer:','FINAL:','The answer is'):
     phrases.append((q,enc(t,phrase)))
    probes.extend([(q+enc(t,'Answer:'),None),(q+enc(t,'FINAL:'),None)])
    if name=='end' and x['domain']=='arith':
     for a in A:numeric.append((q+enc(t,'The number is'),enc(t,' '+x['options'][a]+'\n')))
    # All five source conditions for program endpoints. H/K for natural donors. Complete free continuations.
    if name=='end' or c in 'HK':
     jobs.append(dict(**label,ids=q,kind='slot',limit=256-len(lead),seed=seed('slot',x['item_id'],c)))
    if c in 'HK':jobs.append(dict(**label,ids=q+enc(t,'Answer:'),kind='fill',limit=8,seed=seed('fill',x['item_id'],c)))
  scores=teacher(m,phrases);letters=probe(m,probes,10);nums=iter(teacher(m,numeric))
  for j,v in enumerate(items):
   v.update(lp=scores[j*3:j*3+3],fill=letters[j*2],submit=letters[j*2+1])
   if v['prefix_source']=='end' and v['domain']=='arith':v['num']=[next(nums) for _ in A]
  out=[]
  for k in ['slot','fill']:out+=output(t,e,[x for x in jobs if x['kind']==k],256)
  save(f,dict(fixed=items,free=out));log((tag,'prefix',i))
 if not (p/'extra.json').exists():save(p/'extra.json',dict(role=role(m,t,xs),map=remap(t,e,regular('P',24))))
 stage('slots'+tag,st)
if __name__=='__main__':
 m,t,la=setup();e=live(m,t,18)
 for tag in sys.argv[1:]:test(m,t,e,tag,['R_50271','Tm_50271'])

