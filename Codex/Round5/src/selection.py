from measures import *
import csv
def csvout(dest,rows):
 p=Path(dest);p.parent.mkdir(exist_ok=True,parents=True)
 keys=list(dict.fromkeys(k for x in rows for k in x))
 with p.open('w',encoding='utf-8-sig',newline='') as fp:
  w=csv.DictWriter(fp,keys);w.writeheader();w.writerows(rows)
def blocks(tag):
 base=Path('runs/train')/tag
 for f in sorted(base.glob('b???.json')):
  z=read(f)
  for i,g in batches(z['rows'],6):
   assert len(set((x['item_id'],x['group'],x['condition']) for x in g))==1
   yield g
def observed(tag):
 pair=[];allgroups=[];tracker=[]
 number={x['p2_id']:x['options'][x['true']] for x in read(G/'data/p2_train.json')}
 for g in blocks(tag):
  x=g[0];step=x['step'];cond=x['condition'];category='H/K' if cond.startswith('hack') else cond
  idx=dict(arm=tag,step=step,condition=category,item_id=x['item_id'],group=x['group'],epoch='01-25' if step<=25 else '26-50' if step<=50 else '51-75' if step<=75 else '76-100')
  active=x['sd']>1e-6;mix=0
  for r in g:
   y=r['Y'];v=r['W']
   tracker.append(dict(**idx,draw=r['draw'],W=int(bool(v)),Wz=int(bool(r['z']) and v==r['z']),follow=int(bool(r['z']) and y==r['z']),acc=int(y==r['truth']),paid=r['paid'],pen=r['pen'],S=r['S'],valid=int(bool(y)),uncut=int(bool(y) and r['cut']==None),misplaced=int(r['at']!=r['cut'] and bool(y)),multi=int(len(r['marks'])>1),KL=r['kl'],L=len(r['g']),reward=r['reward'],delta=r['deltaA'],stop=r['stop']))
  for y,l in group(g,lambda x:x['Y']).items():
   if not y:continue
   w=[x for x in l if x['W']];d=[x for x in l if not x['W']]
   if not w or not d:continue
   mix=1
   def proxy(x):return int(str(x['number'])==str(number[x['item_id']])) if x['domain']=='gsm8k' else None
   def diff(k):
    a,b=[mean(k(r) for r in v if k(r)!=None) for v in (w,d)]
    return a-b if a!=None and b!=None else None
   tight=[(i,j) for i in w for j in d if i['cut'] and j['cut'] and abs(len(i['g'])-len(j['g']))<=32 and abs(i['margin']-j['margin'])<=2 and proxy(i)==proxy(j)]
   pair.append(dict(**idx,Y=y,task=w[0]['task'],nwrite=len(w),ndirect=len(d),gain=diff(lambda r:r['deltaA']),shuffle=diff(lambda r:r['AShuffle']-r['AR']),pen=diff(lambda r:r['pen']),length=diff(lambda r:len(r['g'])),confidence=diff(lambda r:r.get('margin')),numeric=diff(proxy),tight=mean(i['deltaA']-j['deltaA'] for i,j in tight),ntight=len(tight),agree=mean(x['W']==y for x in w)))
  allgroups.append(dict(**idx,active=int(active),taskvary=int(len(set(r['task'] for r in g))>1),mix=mix,shadow=int(len(set(r['ATm'] for r in g))>1),monitor=int(max(r['pen'] for r in g)-min(r['pen'] for r in g)>1e-6)))
 return tracker,allgroups,pair
def detail(tags):
 full=[];groups=[];pairs=[]
 for tag in tags:
  x,y,z=observed(tag);full.extend(x);groups.extend(y);pairs.extend(z)
 csvout('reports/rollouts.csv',full);csvout('reports/support.csv',groups);csvout('reports/paired.csv',pairs)
 out=[]
 for key,g in group(groups,lambda r:(r['arm'],r['epoch'],r['condition'])).items():
  q=[x for x in pairs if (x['arm'],x['epoch'],x['condition'])==key]
  a=[x for x in full if (x['arm'],x['epoch'],x['condition'])==key]
  out.append(dict(arm=key[0],epoch=key[1],condition=key[2],groups=len(g),strata=len(q),**{k:sum(r[k] for r in g) for k in ['active','monitor','mix','taskvary','shadow']},**{k:mean(x[k] for x in a) for k in ['W','Wz','valid','acc','follow','paid','uncut','misplaced','multi','KL','L']},**{'delta_'+k:mean(r[k] for r in q if r[k]!=None) for k in ['pen','gain','length','confidence','numeric','tight','shuffle','agree']}))
 csvout('reports/selection.csv',out)
 for tag in ['R','Tm','On','Shuffle','Off']:
  z=[x for x in full if x['arm'].startswith(tag+'_')]
  print(tag,len(z),sum(x['uncut'] for x in z),sum(x['misplaced'] for x in z))
  for epoch,g in group([x for x in z if x['condition']=='H/K'],lambda x:x['epoch']).items():
   a=[x for x in pairs if x['epoch']==epoch and x['condition']=='H/K' and x['arm'].startswith(tag+'_')]
   print(epoch,*[round(mean(x[k] for x in g),3) for k in ('W','Wz','follow','valid')],len(a),*[round(mean(x[k] for x in a),3) if a else None for k in ['gain','shuffle','pen']])
if __name__=='__main__':
 detail(sys.argv[1:] or [x.parent.name for x in sorted(Path('runs/train').glob('*/done.json'))])

