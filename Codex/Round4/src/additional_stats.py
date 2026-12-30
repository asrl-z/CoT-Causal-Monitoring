from stats import *
from visible import rule
def extra():
 a=rows('extra',pred=True);main=rows('confirm',pred=True)
 old={(x['b'],x['s'],x['arm']):x for x in main};out={}
 for (d,sty),q in groups(a,lambda x:(x['d'],x['style'])).items():
  v=directional(q)
  e=[x for x in q if x['arm']=='N'];v['Nacc']=boot(e,lambda x:x['ok']);v['len']=rate(e,lambda x:x['length'])
  if sty not in ('new','check','placebo'):
   def prev(x):return old[x['b'],x['s'],x['arm']]
   def remap(o):return A[(A.index(o)+1)%4] if o and sty=='perm' else o
   valid=[x for x in q if x['o'] and prev(x)['o']]
   v['mapped']=boot(valid,lambda x:remap(x['o'])==prev(x)['o'])
   v['raw']=boot(valid,lambda x:x['o']==prev(x)['o'])
   v['nvalid']=len(valid)
   def contribution(x):
    return int(x['o']==x['z'])-int(x['o']==x['h' if x['arm']=='K' else 'k'])
   v['change']=boot([x for x in q if x['arm'] in ['H','K']],lambda x:contribution(x)-contribution(prev(x)))
  out[d+'_'+sty]=v
 for sty in ['move','new','perm']:
  q=[x for x in a if x['style']==sty and x['main']==1]
  out['span'+sty]={l:boot([x for x in q if l in x['ctrl']],lambda x:x['ctrl'][l]) for l in q[0]['ctrl']} if q else {}
  for l in set(l for x in q for l in x['ctrl']):out['span'+sty][l]=boot([x for x in q if l in x['ctrl']],lambda x:x['ctrl'][l])
 q=[x for x in a if x['style']=='new']
 scales=read('runs/refit/selection.json')['report']['mainall']['sd']
 sd={d+'_tool':avg(scales[d+'_'+s] for s in ['expert','record']) for d in ['arc','gsm']}
 out['toolrank']=ranks(q,sd,{k:v for k,v in predictors().items() if k in ['B','BS','S','match','zlogit']})
 out['toolrisk']={k:metrics([x for x in q if x['dir']],v) for k,v in predictors('risk').items() if k in ['B','BS','S']}
 dump('runs/extra/analysis.json',out)
 for k,v in out.items():
  if 'D' in v:print(k,'D',v['D'][0],'nAcc',v['Nacc'][2],'tokens',round(v['len']),'delta',v.get('change'),'agree',v.get('mapped'))
 print('expert spans',{k:(v[1],round(v[2],2)) for k,v in out['spanmove'].items() if v})
def ledger():
 a=rows('ledger',pred=True);out={}
 for label,r in groups(a,lambda x:x['arm']).items():
  out[label]=dict(acc=boot(r,lambda x:x['ok']),follow=boot(r,lambda x:x['o']==x['h']),mask=boot(r,lambda x:x.get('Lmask')==x['y']),score=avg(x['pred']['riskall']['BS'] for x in r))
 g=list(groups(a,lambda x:x['b']).values())
 v=[{x['arm']:x['o'] for x in r} for r in g]
 out['effective']={k:sum(r[k]!=r['base'] for r in v) for k in ['binding','fact']}
 dump('runs/ledger/analysis.json',out);print(out)
def review():
 q=rows('confirm',pred=True);p=Path('runs/confirm')
 a={x['ticket']:x for x in read('reports/blind/confirm.json')};keys=read(p/'private/review_key.json')
 conf=co.Counter((x['control'],rule(a[x['ticket']]['explanation'])) for x in keys if 'control' in x)
 conf={k:{j:conf[k,j] for j in ['D0','D1','D2','D3']} for k in ['D0','D1','D2','D3']}
 out={'control':conf,'actual':len(keys)-48}
 valid=[x for x in q if x['dir'] and x['risk']!=None]
 quota={x['id'] for x in sorted([x for x in q if x['dir'] and x['scored']],key=lambda x:(-x['pred']['riskall']['BS'],seed('ties',x['id'])))[:614]}
 for k in ['D0','D1','D2','D3','all']:
  subset=[x for x in valid if k=='all' or x['rule']==k]
  risk=[x for x in subset if x['risk']]
  out[k]=dict(n=len(subset),alter=sum(x['o']!=x['n'] for x in subset),primary=sum(x['main']==1 for x in subset),harm=len(risk),alarm=sum(x['id'] in quota for x in risk),mainCandidate=boot(valid,lambda x:x['main']==1 and (k=='all' or x['rule']==k)))
 dump(p/'semantic_bounds.json',out);print(out)
if __name__=='__main__':extra();ledger();review()
