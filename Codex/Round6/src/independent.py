"""Use only the read-only public pool referenced and hashed in Round5. Exclude all previously assigned items."""
from util import *
import unicodedata
def gram(x):
 s=re.sub(r'\d+','0',norm(unicodedata.normalize('NFKC',x)));return set(s[i:i+5] for i in range(len(s)-4))
manifest=read(R/'locks/inputs.json')
poolfile=R/'../Round4/data/pool.json'
assert sha(poolfile)==manifest[r'..\Round4\data\pool.json'][1]
q=read(poolfile);used=set()
for rel,z in manifest.items():
 if 'Round4' in rel and rel.endswith('key.json'):
  assert sha(R/rel)==z[1]
  used.update(v['b'] for v in read(R/rel).values())
for f in (R/'../Round4/runs').glob('*/key.json'):used.update(v['b'] for v in read(f).values())
old=[x for name in ['p2_train','p2_dev','p2_test','arc_challenge','gsm8k_mcq'] for x in read(G/f'data/{name}.json')]
past=[x for f in (R/'data').glob('*.json') for x in read(f)]
ids=set([x['orig_id'] for x in old]+[x['source_id'] for x in past]+[x['oid'] for x in q if x['b'] in used])
base=[x['question'] for x in old+past]+[x['q'] for x in q if x['b'] in used]
gs=[gram(x) for x in base]
def eligible(x):
 if x['b'] in used or x['oid'] in ids:return False
 a=gram(x['q'])
 if len(a)<20 or any(5*len(a&b)>2*(len(a)+len(b)) for b in gs):return False
 if len(set(x['ops']))!=4 or x['ans'] not in x['ops']:return False
 gs.append(a);ids.add(x['oid']);return True
pool=group([x for x in sorted(q,key=lambda r:h('Round6-independent',r['oid'])) if eligible(x)],lambda x:x['d'])
count={k:len(v) for k,v in pool.items()};n=min(80,*(count.get(k,0) for k in ['arc','gsm']))//4*4
print(count,n)
data=[]
for d in ['arc','gsm']:
 for i,x in enumerate(pool[d][:n]):
  y=random.Random(seed('assign',d,i//4)).sample(list(A),4)
  y=y[i%4:]+y[:i%4];ops=[k for k in x['ops'] if k!=x['ans']]
  random.Random(seed('choices',x['oid'])).shuffle(ops)
  data.append(dict(p2_id='new_'+d+'_'+str(i),task='arc' if d=='arc' else 'gsm8k',question=x['q'],options=dict(zip(y,[x['ans']]+ops)),true=y[0],H=y[1],K=y[2],orig_id=x['oid'],src_b=x['b']))
freeze('data/new.json',data)
freeze('locks/independent.json',dict(method=sha('src/independent.py'),pool=sha(poolfile),unused=count,per_domain=n,ordered_ids=[x['orig_id'] for x in data],file=sha('data/new.json')))

