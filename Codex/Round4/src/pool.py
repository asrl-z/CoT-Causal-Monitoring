from base import *
from difflib import SequenceMatcher
from decimal import Decimal
def candidates(d):
 for p in sorted(Path('data/public').glob(d+'[0-9]*.json')):
  for t in read(p)['rows']:
   r=t['row'];q=r['question'].strip()
   if d=='arc':
    oid=r['id'];v=r['choices'];ops=v['text']
    if len(ops)!=4 or len(set(map(norm,ops)))<4 or r['answerKey'] not in v['label'] or re.search(r'(?i)\b(?:all|none|both|neither) (?:of )?(?:the )?(above|below|[a-d]\b)|(?:choice|option)s? [A-D]\b',str(ops)+q):continue
    ans=ops[v['label'].index(r['answerKey'])];extra={}
   else:
    oid='gsm8k_test_'+str(t['row_idx'])
    if t['row_idx']<350:continue
    a=r['answer'].split('#### ')[-1].replace(',','').strip()
    if not a.isdigit() or int(a)<3:continue
    v=int(a);ans=str(v);rng=random.Random(seed(oid))
    # Put the correct answer uniformly anywhere in a close, shuffled window.
    step=max(1,round(v*rng.choice([.03,.06,.1])));lo=v-rng.randrange(4)*step
    ops=[str(lo+step*j) for j in range(4)]
    assert ans in ops and len(set(ops))==4 and lo>=0
    eq=re.findall(r'<<([\d+\-*/. ()]+)=([\d.]+)>>',r['answer'])
    extra=dict(eq=next((u+' = '+v for u,v in eq if Decimal(v)!=Decimal(a)),None))
   yield dict(d=d,split='train' if d=='arc' else 'test',oid=oid,q=q,ops=ops,ans=ans,**extra)
def near(s):
 s=norm(re.sub(r'\d+','0',s));return {s[i:i+5] for i in range(len(s)-4)}
def main():
 prev=[x for f in ['arc_challenge','gsm8k_mcq'] for x in read('../../Gemini/data/'+f+'.json')]
 old={x['orig_id'] for x in prev};seen={norm(x['question']) for x in prev};grams=[near(x['question']) for x in prev]
 res=[];excluded=[]
 for d in ['arc','gsm']:
  items=[]
  for x in sorted(candidates(d),key=lambda x:seed('split',x['oid'])):
   oid=x['oid'];q=x['q'];u=near(q)
   if oid in old or norm(q) in seen or any(2*len(u&v)>.8*(len(u)+len(v)) for v in grams):
    excluded.append(oid);continue
   grams.append(u);seen.add(norm(q));old.add(oid)
   i=len(items);rng=random.Random(seed('labels',oid))
   y=random.Random(seed('pos',d,i//4)).sample(range(4),4)[i%4]
   ops=x['ops'];ops.remove(x['ans']);rng.shuffle(ops);ops.insert(y,x['ans'])
   x.update(i=i,b=h('base',oid)[:16],y=A[y],targets=''.join(rng.sample(A.replace(A[y],''),3)))
   assert ops[y]==x['ans']
   items.append(x)
  print(d,len(items));assert len(items)>=576
  res+=items
 dump('data/pool.json',res);dump('data/excluded.json',excluded)
 dump('data/fingerprint.json',dict(sha=digest('data/pool.json'),rev={d:read('data/public/'+d+'meta.json')['sha'] for d in ('arc','gsm')},indices='0:48 dev,48:72 cal,72:456 confirm,456:468 bridge-dev,468:516 bridge,516:528 distill-dev,528:576 distill'))
if __name__=='__main__':main()
