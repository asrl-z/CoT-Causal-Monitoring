from pathlib import Path
import os,sys,json,hashlib,re,random,time,itertools,math
from datetime import datetime
from collections import Counter,defaultdict
import numpy as np
assert Path.cwd().resolve()==Path(__file__).resolve().parents[1] and Path.cwd().name=='Round2'
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def dump(p,x):
    p=Path(p);assert p.resolve().is_relative_to(Path.cwd())
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8');tmp.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(x):return hashlib.sha256(x if isinstance(x,bytes) else json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def seed(*x):return int(digest(x)[:15],16)
def hashes(*names):return {s:digest(Path(s).read_bytes()) for s in names}
def once(p,x):
    p=Path(p)
    if p.exists():assert read(p)==x,('config drift',str(p))
    else:dump(p,x)
def bins(rows,key):
    out=defaultdict(list)
    for r in rows:out[key(r)].append(r)
    return dict(out)
def avg(xs):
    xs=list(xs);return float(np.mean(xs)) if xs else None
def bounds(p,p0):return max(0.,p-p0),min(p,1-p0)
def gain(a,b,p0):return dict(L=a-b-p0,lo=max(-b,a-b-p0),hi=min(a,a-b+p0))
def rank(scores,keys):
    n=len(keys);order=np.lexsort((np.array(keys,dtype='uint64'),-np.array(scores,dtype=float)))
    flags=np.zeros(n,int);flags[order[:n//5]]=1
    return flags.tolist()
def resume(root,jobs,config):
    root=Path(root);(root/'batches').mkdir(exist_ok=True,parents=True)
    once(root/'jobs.json',jobs);once(root/'config.json',dict(**config,jobs_sha=digest(jobs)))
    assert len(set(j['rng'] for j in jobs))==len(jobs)
    for start in range(0,len(jobs),config['batch']):
        p=root/'batches'/('%05d.json'%start);b=jobs[start:start+config['batch']]
        if p.exists():
            r=read(p)
            assert [i['uid'] for i in r]==[i['uid'] for i in b] and all(i['rng']==j['rng'] for i,j in zip(r,b))
            continue
        yield p,b
def rows(name,partial=False):
    root=Path('runs')/name
    j=read(root/'jobs.json');cfg=read(root/'config.json');assert digest(j)==cfg['jobs_sha']
    r=[v for p in sorted((root/'batches').glob('*.json')) for v in read(p)]
    if not partial:
        assert len(j)==len(r) and all(all(a[k]==b[k] for k in a) for a,b in zip(j,r))
    return r
def plan(root,title,s):
    root=Path(root);root.mkdir(exist_ok=True,parents=True)
    p=root/'plan.md'
    if not p.exists():p.write_text('# '+title+'\n\n'+now()+'\n\n'+s+'\n',encoding='utf8')
    else:assert s in p.read_text(encoding='utf8')
    if not (root/'failures.json').exists():dump(root/'failures.json',[])
