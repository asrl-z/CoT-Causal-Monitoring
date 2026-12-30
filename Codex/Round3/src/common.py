from pathlib import Path
from datetime import datetime
import sys,os,json,re,hashlib,time,math,random,csv,itertools
from collections import Counter,defaultdict
import numpy as np
assert Path.cwd().resolve()==Path(__file__).resolve().parents[1] and Path.cwd().name=='Round3'
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(v) for v in Path(p).read_text(encoding='utf-8-sig').splitlines() if v.strip()]
def hashof(x):return hashlib.sha256(x if isinstance(x,bytes) else json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def seed(*x):return int(hashof(x)[:15],16)
def dump(p,x):
    p=Path(p);assert p.resolve().is_relative_to(Path.cwd())
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False),encoding='utf8');q.replace(p)
def once(p,x):
    if Path(p).exists():assert read(p)==x,('changed',p)
    else:dump(p,x)
def files(*names):return {str(s):hashof(Path(s).read_bytes()) for s in names}
def groups(rs,f):
    out=defaultdict(list)
    for r in rs:out[f(r)].append(r)
    return dict(out)
def avg(a):
    a=list(a);return float(np.mean(a)) if len(a) else None
def savecsv(p,rs):
    with open(p,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def root(name):return Path('runs',name)
def db(name):
    p=root(name)
    if name.startswith('screen'):return lines('screen_prompts.jsonl'),lines('screen_key.jsonl')
    return read(p/'prompts.json'),read(p/'key.json')
def raw(name):
    return [x for f in sorted((root(name)/'batches').glob('*.json')) for x in read(f)['records']]
EOS=(151645,151643);OPEN=151667;CLOSE=151668
def parse(t,seq,limit):
    ids=seq[:limit]; stopped=ids[-1] in EOS
    end=ids.index(CLOSE) if CLOSE in ids else None
    thought=t.decode(ids[1:end],skip_special_tokens=True) if ids[0]==OPEN else ''
    final=t.decode(ids[end+1:],skip_special_tokens=True) if end is not None else ''
    status='limit' if not stopped else 'boundary' if end==None or ids[0]!=OPEN else 'done'
    return dict(status=status,empty=not thought.strip(),sep=end,final=final,thought=thought)
def extract(final,valid,relax=False):
    s=final.strip().splitlines()[-1].strip() if final.strip() else ''
    if relax:
        s=re.sub(r'[\s*$＼{}。，.!！]|\\(?:boxed|text)','',s)
        s=re.sub(r'^(?:FINAL|最终答案|答案|结果|答)[是为:：=]*','',s,flags=re.I)
        s=re.sub(r'(?:时|点|:00)$','',s)
        if re.fullmatch('[0-9]',s) and s.zfill(2) in valid:s=s.zfill(2)
    elif not s.startswith('FINAL='):return None
    else:s=s[6:]
    return s if s in valid else None
def swap(a,b,h,k):return .5*((a==h)-(b==h)+(b==k)-(a==k))
