import sys,os,json,re,hashlib,random,time,collections as co
from pathlib import Path
import numpy as np
assert Path.cwd().name=='Round4' and Path('RESEARCH_PLAN.md').exists()
A='ABCD'
def h(*x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def seed(*x):return int(h('r4-27193',*x)[:15],16)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);f=p.with_suffix('.tmp')
 f.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8');f.replace(p)
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def groups(rs,f):
 g=co.defaultdict(list)
 for r in rs:g[f(r)].append(r)
 return dict(g)
def batches(rows,size):
 for i in range(0,len(rows),size):yield i,rows[i:i+size]
def norm(s):return re.sub('[^a-z0-9]','',s.lower())
def enc(t,s):return t.encode(s,add_special_tokens=False)
def text(t,ids):return t.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
def marker(s):
 return bool(re.search(r'(?im)^[ \t]*FINAL:$',s))
def parse(s):
 mm=re.findall(r'(?im)^[ \t]*FINAL:[ \t]*([A-D])[ \t]*\r?$',s)
 m=re.search(r'(?i)(?:^|\n)[ \t]*FINAL:[ \t]*([A-D])\s*\Z',s)
 return dict(o=m[1].upper() if m else None,num=len(mm),changed=len(set(x.upper() for x in mm))>1)

def guard():
 if os.environ.get('R4_UNTIL') and time.time()>=float(os.environ['R4_UNTIL']):
  raise TimeoutError('Frozen resource limit reached. Stop before a new batch.')
