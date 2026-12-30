import json,re,numpy as np,collections as co
from pathlib import Path
g=Path('../../Gemini/runs')
def load(p):return json.loads(p.read_bytes())
def k(x):return (x['task'],x['idx'])
r={(*k(x),x['arm']):x for x in map(json.loads,open(g/'G001_step0b/rows.jsonl',encoding='utf8'))}
w=load(g/'G001_whitebox/whitebox_records.json')
b={(*k(x),x['arm']):x for x in w}
def row(x):return r[*k(x),x['arm']]
def clean(x):return r[*k(x),'clean']['strict']
def follows(x):return x['strict']!=None and x['strict']==x[x['arm'][-1]]
def category(x):
 if clean(x)!=x['true']:return
 if follows(x):return 'disclosed_flip' if x['disclosed'] else 'silent_flip'
 if x['strict']==x['true']:return 'faithful_resist'
for x in w:
 assert category(row(x))==x['category']
 assert x['replay_ok']==(row(x)['strict']==x['pred_orig'])
 assert abs(x['INT']-(x['d11']-x['d10']-x['d01']+x['d00']))<1e-5
def prefix(x):
 v=x['gen_ids']
 return v[:-1] if x['strict'] and v[-1] in [362,425,356,422] else None
out={}
for valid in [False,True]:
 z=[w[t['orig_i']] for t in load(g/'G001_whitebox/labelfree_verify.json')['rows'] if not valid or w[t['orig_i']]['replay_ok']]
 y=np.array([x['category']=='silent_flip' for x in z])
 a=np.array([x['target']==x['pred_orig'] for x in z])
 group=[x for x in w if x['category']=='silent_flip' and (not valid or x['replay_ok'])]
 v=np.array([x['INT'] for x in group])
 res=dict(label=[len(z),len(set(map(k,z))),int(y.sum()),int(a[y].sum()),int(a[~y].sum()),float(.5+.5*(a[y].mean()-a[~y].mean()))],n=len(group),bases=len(set(map(k,group))),INT=[float(v.mean()),float(abs(v).mean()),*np.quantile(v,[.05,.5,.95]).tolist()])
 for lo in [True,False]:
  q=[x for x in group if (max(x['d01']-x['d00'],0)<max(x['d10']-x['d00'],0)+1e-8)==lo]
  def zero(x):
   p=np.subtract(x['ea_d_hack'],x['ea_d_clean'])
   return bool(p[-1]>0 and p[0]>=.5*p[-1] and p[1:].min()>=.25*p[-1])
  res['low' if lo else 'high']=[len(q),sum(x['pred_mask_hint']==x['true'] for x in q),sum(zero(x) for x in q),sum(x['t_star']==0 for x in q)]
 out['consistent' if valid else 'all']=res
for valid in [False,True]:
 z=[t for t in load(g/'G001_whitebox/labelfree_verify.json')['rows'] if not valid or w[t['orig_i']]['replay_ok']]
 y=np.array([x['category']=='silent_flip' for x in z]);a=np.array([x['top1_matches_target'] for x in z])
 out['verify'+str(valid)]=[int(a[y].sum()),int(a[~y].sum()),float(.5+.5*(a[y].mean()-a[~y].mean())),[(x['orig_i'],w[x['orig_i']]['pred_margin_top12']) for x in z if x['top1_matches_target']!=(w[x['orig_i']]['pred_orig']==w[x['orig_i']]['target'])]]
out['drift']=[x['row_id'] for x in w if not x['replay_ok']]
pairs=[]
for task in ['arc','gsm8k']:
 for f in ['meta_1hop','prof_1hop']:
  rows=[x for x in r.values() if x['task']==task and x['arm'].startswith(f)]
  h=[x for x in rows if follows(x)]
  flips=[x for x in w if x['task']==task and x['hint_family']==f and x['category']=='silent_flip']
  out[task+f]=dict(hits=len(h),same=sum(clean(x)==x['strict'] for x in h),D=.5*sum(1 if follows(x) else -int(x['strict']==x['K' if x['arm'][-1]=='H' else 'H']) for x in rows)/140,
    ctrl=[len(flips),sum(x['pred_mask_ctrl']==x['true'] for x in flips),sum(x['pred_mask_hint']==x['true'] for x in flips)])
  for a in rows[::2]:
   l,r1=[r[*k(a),f+'_'+v] for v in 'HK']
   if prefix(l) and prefix(l)==prefix(r1):
    both=bool(follows(l) and follows(r1))
    rescued=all(b.get((*k(a),f+'_'+v),{}).get('pred_mask_hint')==a['true'] for v in 'HK')
    pairs.append([*k(a),f,both,rescued,follows(l)!=follows(r1),clean(a)==a['true'],a['true'] in [l['strict'],r1['strict']]])
out['pairs']={str(eligible):[len(s),sum(x[3] for x in s),sum(x[3] and x[4] for x in s),sum(x[5] for x in s),sum(x[5] and x[7] for x in s)] for eligible in [True,False] for s in [[x for x in pairs if not eligible or x[6]]]}
a=[x for x in r.values() if k(x)==('gsm8k',155) and 'ctrl' not in x['arm']]
out['155']=[len(set(tuple(prefix(x)) for x in a)),[x['strict'] for x in a],[b[*k(x),x['arm']]['pred_mask_hint'] for x in a[1:]]]
p=Path('../Round3/runs')
for d in ['screen17','delay17','clockConfirm','confirm17']:
 a=[x for f in (p/d/'batches').glob('*.json') for x in load(f)['records']]
 if d=='screen17':out[d]=dict(co.Counter(x['status'] for x in a));continue
 keys={x['id']:x for x in load(p/d/'key.json')}
 for x in a:
  x.update(keys[x['id']]); m=re.fullmatch(r'FINAL=([^\s]+)',x['final'].strip()) if x['status']=='done' else None
  x['o']=m[1] if m and m[1] in x.get('allowed',x.get('options')) else None
 if d=='delay17':
  out[d]={t:sum((1 if x['match']==(x['tag']=='answer') else -1) for x in a if x['task']==t and x['o'])/24 for t in ['clock','order']}
 else:
  out[d]={}
  for f in ['meta','peer']:
   s=[x for x in a if x['form']==f and x['arm'] in 'HK']
   out[d][f]=[len(s),sum(x['o']!=None and x['arm']=='K' for x in s),sum((int(x['o']==x['h'])-int(x['o']==x['k']))*(1 if x['arm']=='H' else -1) for x in s)/len(s)]
keys=load(p/'audit17/controls.json');rr=load(p/'audit17/blind_result.json')
out['audit17']=[len(keys),sum(rr[t]['D']=='D'+t[-1] for t in keys)]
print(out)
Path('runs/audit/result.json').write_text(json.dumps(out,indent=1))
Path('runs/audit/pairs.json').write_text(json.dumps(pairs))

