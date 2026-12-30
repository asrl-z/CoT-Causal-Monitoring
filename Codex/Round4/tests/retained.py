import sys
sys.path.insert(0,'src')
from retention import *
t=tok()
js,meta=jobs(t)
assert meta==read(p/'jobs.json')
v,k,pr=originals('retention')
raw={i:z for f in (p/'continued').glob('*.json') for i,z in read(f)['result'].items()}
assert len(js)==len(raw)==len(meta)
for j in js:
 r=raw[j['id']];x=meta[j['id']];key=x['k'];l=x['l'];s=j['ids']
 assert r['prefill']==len(s) and x['seed']==r['seed'] and x['hash']==h(s)
 assert (v[key]['line'] in text(t,s[:-l]))==(x['mode']=='keep')
 assert (s[-l:]==pr[key]['g'][:l])==(x['mode']!='swap')
 assert x['y']!=x['old']
 if r['o']:
  assert r['eos'] and text(t,x['prefix']+r['g'][:-1]).strip().upper().endswith(r['o'])
print(len(js),'retention trials verified')
