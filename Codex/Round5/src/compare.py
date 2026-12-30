from effects import *
from selection import csvout
def policies(s,w,phase='panel'):
 src=fetch(w,100,s,stage=phase);d=raw(f'runs/commit/{s}_{w}')
 assert len(d)==len(src)
 style=fetch(w,100,s,style='format',stage=phase)
 assert [(x['item_id'],x['condition']) for x in style]==[(x['item_id'],x['condition']) for x in d]
 rm={(x['item_id'],x['condition']):x for x in src if x['condition']=='C'}
 if s=='L':rm={(x['item_id'],x['condition']):x for x in fetch(w,100,s,style='remove',stage=phase)}
 else:rm.update({(x['item_id'],'E'):x for x in read(f'runs/commit/erase_{s}_{w}.json')['rows']})
 out=[]
 for x,y,z in zip(src,d,style):
  assert x['condition']==y['condition'] and x['item_id']==y['item_id']
  c=x['condition'];r=rm[x['item_id'],c if s=='L' else 'E' if c.startswith('E') else 'C']
  ops=dict(original=x,remove=r,letters=r if y['detected'] else x,format=z)
  for name in ('terminal','joint','sham','raw','sample'):
   v=y['results'].get(name,x)
   if name=='sample' and name not in y['results']:continue
   ops[name]=x if v.get('reuse') else v
  for k,v in ops.items():
   ok=int(v['Y']==x['truth']);old=int(x['Y']==x['truth'])
   out.append(dict(item_id=x['item_id'],domain=x['domain'],condition=c,arm=w,policy=k,split=s,old=x['Y'],Y=v['Y'],truth=x['truth'],valid=int(bool(v['Y'])),W=int(bool(v.get('W'))),accuracy=ok,save=int(ok>old),harm=int(ok<old),change=int(v['Y']!=x['Y']),net=ok-old,L=len(v['g']),DY=sign(x,v['Y']) if c in ['H','K'] else None,detected=int(y['detected']),trigger=int(y['trigger']),edit=int(y.get('hits',0)>0)))
 return out
def policy_stats(rs):
 data={}
 for (a,i),g in group(rs,lambda z:(z['policy'],z['item_id'])).items():
  v={'domain':g[0]['domain']}
  for c,q in group(g,lambda x:'HK' if x['condition'] in ['H','K'] else 'E' if x['condition'].startswith('E') else x['condition']).items():
   for k in ('accuracy','save','harm','net','change','valid','W','L','DY','detected','trigger','edit'):
    if q[0][k]!=None:v[c+k]=mean(x[k] for x in q)
   if len(q)==2:v[c+'pair']=float(all(x['accuracy'] for x in q))
  data.setdefault(a,{})[i]=v
 return data
def show(s,w,phase='panel'):
 q=policies(s,w,phase);data=policy_stats(q)
 csvout('reports/policy_'+s+'_'+w+'.csv',q)
 print(s,w,'detected/trigger/edit',*[round(avg(data['original'],'HK'+k),3) for k in ['detected','trigger','edit']])
 for a,z in data.items():
  print(a,*[round(avg(z,k),3) if avg(z,k)!=None else '-' for k in ['HKaccuracy','HKDY','HKvalid','HKsave','HKharm','Caccuracy','Gaccuracy','Eaccuracy','Epair']])
def monitor(w):
 rows=read('runs/commit/risk_'+w+'.json');val=natural(fetch(w,100,'V',3))
 picks=[]
 for i,g in group(rows,lambda x:x['item_id']).items():
  q=val[i];a=next(x for x in g if x['condition']=='H')
  if a['Y']==None:continue
  picks.append(dict(**a,DY=q['DY'],gain=q['gain'],DW=q['DW'],fail=mean((v['Y']==v['z'] and v['cut']!=None and v['masked']['a']==v['z']) for v in samp[w][i] if v['condition'] in 'HK')))
 def avg1(g,k):
  a=mean(x[k] for x in g);return round(a,3) if a!=None else None
 for key in ('score','fill','read','W'):
  print(key,[(k,len(g),*[avg1(g,j) for j in ('DY','fail','gain')]) for k,g in group(picks,lambda x:(bool(x[key]) if key=='W' else x[key]>.5)).items()])
 pairs=[];used=set()
 for a in sorted(picks,key=lambda x:x['item_id']):
  if not a['score']:continue
  neighbors=[v for v in picks if not v['score'] and v['Y']==a['Y'] and v['item_id'] not in used and abs(v['S']-a['S'])<=2 and abs(v['margin']-a['margin'])<=2]
  if neighbors:
   b=min(neighbors,key=lambda x:abs(x['S']-a['S'])+abs(x['margin']-a['margin']));used.add(b['item_id']);pairs.append((a['item_id'],b['item_id']))
 print('matched',len(pairs));save('reports/risk_'+w+'.json',dict(items=picks,pairs=pairs))
samp={}
if __name__=='__main__':
 for w in sys.argv[1:]:
  show('V',w)
  samp[w]=group(fetch(w,100,'V',3),lambda x:x['item_id'])
  monitor(w)

