"""Isolate calibrated B / BS from obsolete raw-score threshold columns, without refitting."""
from base import *
a=read('runs/confirm/statistics.json')['risk']
info=read('runs/refit/selection.json')['report']
for name,q in a.items():
 th=info['risk'+name.split('From')[1]]['threshold']
 for k,v in q.items():
  if k not in ('B','BS'):v['fixed']=None
  else:v['threshold']=th['B' if k=='B' else 'S']
 print(name,[(k,round(q[k]['auc'],4),round(q[k]['ap'],4),q[k]['quota'][1],round(q[k]['fixed'][6],4),round(q[k]['fixed'][7],4)) for k in ['B','BS']])
dump('runs/confirm/risk_corrected.json',a)
