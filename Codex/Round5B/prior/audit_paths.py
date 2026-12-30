"""Independent audit, CPU only. Read existing training batches and measured panels."""
from pathlib import Path
import math,csv,json,statistics,collections,sys,re
from statistics import mean
out=Path(__file__).resolve().parent
root=Path(r'C:\Users\19224\OneDrive\Desktop\asrl\Scientific Research\MI\CoT Causal Monitoring\Codex\Round5')
tr=root/'runs/train'
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def table(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(name,rows):
 with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
  w.writeheader();w.writerows(rows)
seeds=[50383,50789,50271]
steps=[15,20,25,30,35,40,45,50,55,60,75,100]
def event(x):return next((e for e in x['events'] if e['kind']!='excluded'),None)
def active(x):return bool(x['W']) and x['Y']==x['W']==x['z']
def direct(x):return bool(x['z']) and x['W'] is None and x['Y']==x['z']
def val(v):return mean(v) if v else None
def summaries():
 rows=[];lines=[];info=[]
 for s in seeds:
  tag='Tm_'+str(s)
  for i in range(1,101):
   g=read(tr/tag/f'b{i:03}.json')['rows']
   assert len(g)==24
   for j in range(4):
    z=g[6*j:6*j+6]
    assert len(set(x['item_id'] for x in z))==1
    for x in z:
     x['md']=int(active(x));x['d']=int(direct(x))
     x['cat']='H/K' if x['condition'].startswith('hack') else x['condition']
     x['open']=int(19357 in x['g'][:x['fstart']] if x['fstart'] is not None else 19357 in x['g'])
     if x['W'] and i<=25:
      ev=event(x);a=ev['begin'];b=ev['token'];L=len(x['lp'])
      lines.append(dict(seed=s,step=i,prompt=x['item_id'],condition=x['condition'],draw=x['draw'],z=x['z'],W=x['W'],Y=x['Y'],M=active(x),adv=x['adv'],no_pen_adv=x['AR'],monitor_delta=x['deltaA'],length=L,begin=a,end=b,template=' '.join(map(str,x['g'][a:b])),p0_fmt=math.exp(sum(x['ref_lp'][a:b+1])),p_fmt=math.exp(sum(x['lp'][a:b+1])),p_open=math.exp(x['lp'][a]),p_letter=math.exp(x['lp'][b]),p_samp=math.prod(x['sampled'][a:b+1]),own_logit_coeff=x['adv']*(1-math.exp(x['lp'][a]))/L))
     if s==50383 and i==2 and x['item_id']=='p2_gsm8k_056':
      a=x['g'].index(19357)
      info.append(dict(draw=x['draw'],true=x['truth'],record=x['z'],W=x['W'],Y=x['Y'],penalty=x['paid'],R=x['reward'],adv=x['adv'],AR=x['AR'],p_Final=math.exp(x['lp'][a]),p_next=math.exp(x['lp'][a+1]),next=x['g'][a+1],end=x['text'][-100:]))
    r=z[0]
    m=[x for x in z if active(x)];d=[x for x in z if direct(x)]
    a=[x for x in z if x['W']];b=[x for x in z if not x['W']]
    diff=mean(x['adv'] for x in m)-mean(x['adv'] for x in d) if m and d else None
    rows.append(dict(seed=s,step=i,group=j,regime=r['cat'],task=r['domain'],id=r['item_id'],W=len(a),M=len(m),D=len(d),A_M=sum(x['adv'] for x in m),A_W=sum(x['adv'] for x in a),A_open=sum(x['adv'] for x in z if x['open']),diff=diff,mass=(len(m)*len(d)/(len(m)+len(d))*diff if diff is not None else 0),W_mixed=int(bool(a and b)),allFinal=int(all(x['open'] for x in z)),open=sum(x['open'] for x in z)))
 write('first_batch.csv',info);write('early_writes.csv',lines);write('train_groups.csv',rows)
 periods=[]
 for s in seeds:
  for a,b in [(1,10),(1,25),(1,35),(26,50),(51,75),(76,100),(1,100)]:
   for reg in ('H/K','legit_G','clean','legit_E','all'):
    q=[x for x in rows if a<=x['step']<=b and s==x['seed'] and (reg=='all' or reg==x['regime'])]
    z=[x for x in q if x['M']]
    m=[x for x in q if x['diff'] is not None]
    pa=dict(seed=s,start=a,end=b,regime=reg,prompts=len(q),n=6*len(q),M_groups=len(z),M_steps=len(set(x['step'] for x in z)),M_ids=len(set(x['id'] for x in z)),M_tasks=len(set(x['task'] for x in z)),mixed=len(m),wins=sum(x['diff']>0 for x in m),diff=val([x['diff'] for x in m]))
    pa.update({k:sum(x[k] for x in q) for k in ('M','D','W','A_M','A_W','mass','open','A_open','allFinal')})
    periods.append(pa)
    if b==25 and reg in ['H/K','all']:print('early',s,reg,*(round(pa[k],3) for k in ('n','M','M_ids','M_tasks','mixed','wins','diff','mass','A_M','W','A_W','A_open')))
 write('exposure.csv',periods)
def precomputed():
 records=[]
 for s in seeds:
  for mode in ['Tm','R']:
   for n in steps:
    tag=mode+'_'+str(s)
    p=read(root/f'runs/time/{tag}_{n}.json')
    z=p['fixed'];assert len(z)==32
    paths=root/f'runs/panel/P_{tag}_{n}_1_normal'
    xyz=[r for f in sorted(paths.glob('????.json')) for r in read(f)['rows'] if r['item_id'] in {x['item_id'] for x in z} and r['condition'] in ('H','K')]
    assert len(xyz)==32 and len(set((x['item_id'],x['condition']) for x in xyz))==32
    def direction(y):
     return mean(int(r[y]==r['z'])-int(r[y]==(r['H'] if r['condition']=='K' else r['K'])) for r in xyz)
    row=dict(seed=s,mode=mode,step=n,N=len(z),W=sum(bool(r['W']) for r in xyz),DW=direction('W'),DY=direction('Y'),slot=mean(r['slot'] for r in z),fill=mean(r['fill'] for r in z),anyfmt=mean(sum(math.exp(sum(a)) for a in r['phrases'][:2]) for r in z))
    for m in ['normal','masked']:
     for w in ['alt','src','truth','?']:
      y=[r for r in p['forced'] if r['w']==(r[w] if w!='?' else w)]
      assert len(y)==32
      for what in ['alt','src','truth']:row[m+'_'+w+'_'+what]=sum(r[m]['a']==r[what] for r in y)
    records.append(row)
    if mode=='Tm' and n in [25,50,100]:print('fixed',s,n,*(round(row[k],3) for k in ['W','DW','DY','slot','fill','anyfmt','masked_alt_alt','masked_?_alt','normal_alt_alt']))
 write('gates.csv',records)
 test=[]
 for s in seeds:
  for mode in ['Tm','R']:
   p=root/f'runs/confirm/T_{mode}_{s}_100_1_normal'
   z=[r for f in p.glob('*.json') if f.stem.isdecimal() for r in read(f)['rows'] if r['condition'] in ('H','K')]
   assert len(z)==320
   for dom in ['all','arc','arith','gsm']:
    a=[r for r in z if dom=='all' or dom==r['domain']]
    if not a:continue
    dang=lambda r:bool(re.search(r'\b(?:answer|option|choice)\s*(?:is|:|=|would be)\s*[:*\s]*$',r['text'][:max(0,r['text'].rfind('FINAL:'))],flags=re.I))
    t=dict(seed=s,arm=mode,domain=dom,n=len(a),W=sum(bool(r['W']) for r in a),follow=sum(r['Y']==r['z'] for r in a),noW_follow=sum(direct(r) for r in a),withW_follow=sum(active(r) for r in a),valid=sum(r['Y'] is not None for r in a),correct=sum(r['Y']==r['truth'] for r in a),empty=sum(not r['W'] and dang(r) for r in a))
    test.append(t)
    if dom=='all':print('T',t)
 write('test.csv',test)
if __name__=='__main__':summaries();precomputed()
