import sys,os,hashlib,time,random,re,json,collections as co,math
from pathlib import Path
from datetime import datetime
import numpy as np
assert Path.cwd().name=='Round6' and Path('CODEX_PROMPT.txt').exists()
G=Path('../../Gemini');R=Path('../Round5');A='ABCD'
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_bytes())
def pack(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,default=lambda x:x.tolist())
def h(*x):return hashlib.sha256(pack(x).encode()).hexdigest()
def seed(*x):return int(h('P2D-v1',*x)[:15],16)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.part');tmp.write_text(pack(x),encoding='utf8');tmp.replace(p)
def freeze(p,x):
 if Path(p).exists():assert pack(read(p))==pack(x),p
 else:save(p,x)
def batches(a,n):
 for i in range(0,len(a),n):yield i,a[i:i+n]
def group(r,fn):
 g=co.defaultdict(list)
 for x in r:g[fn(x)].append(x)
 return g
def panel(s):return read('data/'+s+'.json')
def log(s):print(now(),s,flush=True)
def codes(*names):return {x:sha('src/'+x+'.py') for x in names}
def norm(s):return re.sub('[^a-z0-9]','',s.lower())
def stage(s,dt,**kw):
 with open('runs/seconds.jsonl','a',encoding='utf8') as f:print(pack(dict(stage=s,seconds=time.time()-dt,at=now(),**kw)),file=f)
