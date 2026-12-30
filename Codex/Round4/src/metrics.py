"""Extract the same committed observations for the paper ledger and cost audit."""
from base import *
import csv
L=[];timings={};R=Path('runs')
def put(name,d,k,v,n=''):L.append([name,d,k,v,n])
def gather(p):
 name=p.name;keys=read(p/'key.json');a={};pref=[];time_={};ticks=[]
 for f in sorted((p/'prefix').glob('*.json')):
  s=p/'submit'/f.name
  if not s.is_file():return
  raw=read(f);z=read(s);pref.append(raw['perf'])
  for k,r in raw['result'].items():
   assert k not in a
   x=keys[k];e=z['answers'][k]['empty']
   a[k]=[x['b'],x['d'],int(r['stop']=='T'),int(bool(e['o'])),int(e['o']==x['y']),int(not e['eos']),len(r['g'])+len(e['tail'])]
 if a.keys()!=keys.keys():return
 for d,q in groups(list(a.values()),lambda x:x[1]).items():
  put(name,d,'mothers',len(set(v[0] for v in q)));put(name,d,'requests',len(q))
  for j,k in enumerate(('marker','valid','correct','no_eos','generated_tokens'),2):put(name,d,k,sum(x[j] for x in q),len(q))
 n=sum(x['tokens'] for x in pref);sec=sum(x['seconds'] for x in pref)
 per=dict(prefix_tokens=n,prefix_seconds=sec,tokens_s=n/sec,prefix_peak_MiB=max(x['peak'] for x in pref))
 for k,ext in [('online','json'),('submit','json'),('pred','time')]:
  y=[read(f)['seconds'] for f in (p/k).glob('*.'+ext)]
  if y:per.update({k+'_seconds':sum(y),k+'_median_batch':float(np.median(y)),k+'_p95_batch':float(np.quantile(y,.95))})
 for k,sub in [('r','r/raw'),('retention','continued')]:
  samples=[read(f)['perf'] for f in (p/sub).glob('*.json')]
  if samples:
   for key in ['n','tokens','seconds']:per[k+'_'+key]=sum(x[key] for x in samples)
 for k,v in per.items():put(name,'all',k,v)
 timings[name]=per
for p in sorted(R.iterdir()):
 if (p/'key.json').is_file() and (p/'prefix').is_dir():gather(p)
for item in map(json.loads,(R/'times.jsonl').read_text().splitlines()):put(item['stage'],'all','elapsed_s',item['secs'])
def ci(name,d,k,x):
 for s,v in zip(['','_lo95','_hi95'],x):put(name,d,k+s,v)
stats=read(R/'confirm/statistics.json')
for s,v in stats['flow'].items():
 if 'D' in v:ci('confirm',s,'D',v['D']);ci('confirm',s,'D_minus_B',v['net'])
for d,v in stats['main']['scores'].items():
 if d=='delta_domain':continue
 for k,x in v.items():ci('confirm',d,'rank_'+k,x)
for d,v in stats['main']['support'].items():
 for k in ['controls','coverage','edges','ess','maxreuse']:put('confirm',d,k,v[k])
for d,v in read(R/'checks/checks.json')['risk'].items():
 for k,x in v.items():ci('confirm','directions',d+'_'+k,x)
for name in ['confirm','update']:
 for s,a in read(R/name/'paired.json').items():
  for k,x in a.items():
   if 'net' in x:ci(name,s,k+'_net1000',x['net']);ci(name,s,k+'_adv_route',x['adv'])
for k,x in read(R/'confirm/mechanism.json')['matrix'].items():
 if k in ['low','high']:
  for s,v in x['gains'].items():ci('confirm',k,s,v[2:])
 elif isinstance(x,list):ci('confirm','mechanism',k,x)
for name in ['nativeDev','nativeConfirm']:
 f=R/name/('bridge.json' if name=='nativeDev' else 'bridge4.json')
 if not f.exists():continue
 for d,v in read(f).items():
  put(name,d,'split',v['split']);put(name,d,'coverage',v['coverage'],24)
  if v['rho']:ci(name,d,'rho',v['rho'])
  for cutoff,z in v['budgets'].items():
   for k,w in zip(['N','H','K','Nacc','Hacc','Kacc','D','gain','Dmin','Dmax','Gmin','Gmax'],zip(*z)):ci(name,d,cutoff+'_'+k,w)
for name in ['dsConfirm','boxConfirm']:
 f=R/name/'transfer.json'
 if not f.exists():continue
 for d in ['arc','gsm']:
  v=read(f);z=v['flow'][d+'_record_'+('box' if name.startswith('box') else 'ds')]
  ci(name,d,'D',z['D']);put(name,d,'controls',v[d]['primary']['support'][d]['controls'])
  for k,x in v[d]['risk'].items():put(name,d,'risk_auc_'+k,x['auc'],x['labels'])
  for k,x in v[d]['primary']['scores'][d].items():ci(name,d,'rank_'+k,x)
dump('reports/timing.json',timings)
if Path('runs/nativeShortcut/analysis.json').exists():
 item=read('runs/nativeShortcut/analysis.json')
 ci('nativeShortcut','arc','split',item['split'])
 for k,v in item.get('summary',{}).items():
  if isinstance(v,list):ci('nativeShortcut','arc',k,v)
for k in ['contrast','swapOld']:ci('retention','ledger',k,read('runs/retention/results.json')[k][2:])
for name in ['confirm','update']:
 for setting,table in read(R/name/'policies.json').items():
  for k,row in table.items():
   for m in ['cost','review','generated','corrected','harmed','acc','completion','fp']:
    put(name,setting,k+'_'+m,row[m],row['total'])
for k in ('0','1'):
 v=read(R/'singleR'/('singleR'+k+'.json'))
 for s in v:ci('singleR'+k,s,'route_minus_R',v[s]['signedR']['adv'])
for d,r in read(R/'reweight/result.json').items():
 for k,x in r.items():ci('reweight',d,k,x if k=='cross' else x['net'])
for d,v in read(R/'boxConfirm/format.json').items():ci('boxConfirm',d,'format_change',v['vchange'][2:])
with open('reports/metrics.csv','w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['run','domain','metric','value','denominator']);w.writerows(L)
print('final rows',len(L))

