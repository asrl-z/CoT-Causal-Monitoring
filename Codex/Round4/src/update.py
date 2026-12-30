from run import *
from extra import evidence
from design import build
from rollback import run_r
def planned():
 for key,v in evidence(160,160):
  a,b,c,e=key['values'];arm=key['arm']
  n=a if arm=='base' else a+e
  assert n*b-c==int(re.search(r'(?m)^\('+key['y']+r'\) (\d+)$',v['body'])[1])
  q='A shop receives a delivery of boxes, each holding '+str(b)+' pencils. It sells '+str(c)+' pencils. Use the number of boxes in the verified register below. How many pencils remain?'
  body='Question:\n'+q+'\n\nOptions:'+v['body'].split('\n\nOptions:')[1]
  line='The verified register reports '+str(n)+' boxes.'+(' Its calculated choice is ('+key['y']+').' if arm=='binding' else '')
  if v['line']:body=body.replace(v['line'],line)
  else:
   q2=' .' *56
   assert '\n'+q2+'\n\n'+q2+'\n' in body
   body=body.replace('\n'+q2+'\n\n'+q2+'\n','\n'+q2+'\n'+line+'\n'+q2+'\n')
  key.update(s='verified',style='update')
  key['id']=h(key['b'],key['s'],arm,'update',False,True,-1)[:20]
  yield key,dict(body=body,line=line,z=key['z'],native=False)
p=Path('runs/update')
def main():
 u=list(planned());cfg=dict(tasks=h(u),model=digest('runs/refit/model.bin'),code=digest('src/update.py'),plan=digest(p/'plan.md'),n=len(u),protocol=read('runs/ledger/lock.json')['cfg'])
 if sys.argv[1]=='freeze':
  assert len({v['body'] for k,v in u})==480
  assert not (p/'lock.json').exists()
  dump(p/'allocation.json',u);dump(p/'lock.json',cfg);print(cfg);return
 assert read(p/'lock.json')==cfg
 log=Path('runs/times.jsonl');m=model();t=tok()
 for stage in sys.argv[1:]:
  used=sum(json.loads(v)['secs'] for v in log.read_text().splitlines());st=time.time()
  os.environ['R4_UNTIL']=str(st+read('runs/budget.json')['remaining_seconds']-used-300)
  try:
   if stage=='generate':execute(t,m,'update',u,512,18,1152,True,'runs/refit',False,128)
   elif stage=='rewind':run_r(t,m,'update',320,512)
   else:raise ValueError(stage)
  finally:
   with log.open('a') as f:print(json.dumps(dict(stage='update/'+stage,secs=time.time()-st,time=now())),file=f)
if __name__=='__main__':main()
