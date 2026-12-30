from run import *
def main():
 cfg=read('runs/ztest/lock.json');tasks=read('runs/ztest/requests.json')
 assert cfg['digest']==h(tasks) and cfg['model']==digest('runs/ztest/model.bin') and cfg['code']==digest('src/zrun.py')
 log=Path('runs/times.jsonl');used=sum(json.loads(v)['secs'] for v in log.read_text().splitlines());st=time.time()
 os.environ['R4_UNTIL']=str(st+read('runs/budget.json')['remaining_seconds']-used-300)
 try:execute(tok(),model(),'ztest',tasks,512,18,1152,True,'runs/ztest',False,192)
 finally:
  with log.open('a') as f:print(json.dumps(dict(stage='ztest/generate',secs=time.time()-st,time=now())),file=f)
if __name__=='__main__':main()
