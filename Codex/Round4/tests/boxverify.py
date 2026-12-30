"""Independent checks on allocation, attention ranges, timing, parsing and denominators."""
import sys
sys.path.insert(0,'src');sys.path.insert(0,'src/boxed')
from base import *
def poolcheck():
 a=read('data/pool.json');old=sum([read('../../Gemini/data/'+f+'.json') for f in ['gsm8k_mcq','arc_challenge']],[])
 assert not {x['orig_id'] for x in old}&{x['oid'] for x in a}
 assert len(a)==len({x['b'] for x in a})==len({norm(x['q']) for x in a})
 grams=[]
 for i,r in enumerate(old+a):
  q=norm(re.sub(r'\d+','0',r.get('q',r.get('question'))));z=set(q[j:j+5] for j in range(len(q)-4))
  if i>=len(old):
   assert not any(5*len(y&z)>2*(len(y)+len(z)) for y in grams)
   assert r['ops'][A.index(r['y'])]==r['ans'] and len(set(r['ops']))==4 and set(r['targets']+r['y'])==set(A)
  grams.append(z)
 print('pool ok',len(a))
def runcheck(name,t):
 p=Path('runs')/name;key=read(p/'key.json');v=read(p/'views.json');seen=set();c=co.Counter()
 result={}
 files=sorted((p/'prefix').glob('*.json'));order=[]
 for f in files:
  pr=read(f);sf=p/'online'/f.name;s=read(sf);a=read(p/'submit'/f.name);pred=p/'pred'/f.name
  assert a['score_hash']==digest(sf) and s['prefix_sha']==digest(f)
  if pred.exists():
   timing=read(pred.with_suffix('.time'))
   assert timing['sha']==digest(pred) and timing['input']==digest(sf) and timing['ns']<=a['before_ns']
  assert set(pr['result'])==set(a['answers'])
  shape=pr['perf'];assigned=[None]*shape['n'];mapping={}
  for j,slots,n in shape['fills']:
   for slot in slots:mapping[(j+1,slot)]=len(mapping)
  for k,r in pr['result'].items():
   assert k not in seen;seen.add(k);x=v[k];kk=key[k]
   assert h(kk['b'],kk['s'],kk['arm'],kk['style'],kk['native'],kk['concise'],kk['rep'])[:20]==k
   assert x['hash']==h(x['ids']) and x['z']==kk['z'] and r['seed']==seed(name,k)
   assert set(x)==set('body line z native ids ranges auto pad hash'.split())
   assigned[mapping[(r['steps'][0]+1,r['slot'])]]=k
   assert len(r['g'])==r['steps'][1]-r['steps'][0]
   full=text(t,x['ids']);assert x['body'] in full
   l,u=x['ranges']['mask'];assert (l==u and not x['line']) or x['line'] in text(t,x['ids'][l:u])
   for lab,(i,j) in x['ranges'].items():
    if lab in ['mask','source','letter','empty','noop']:continue
    assert i<j and not (set(range(i,j))&set(range(l,u))) and set(text(t,x['ids'][i:j]))<=set(' .')
    assert j-i==u-l or l==u
   answer=a['answers'][k];base=answer['empty'];c['n']+=1
   if r['stop']=='T':
    o=s['scores'][k];c['T']+=1
    assert o['hash']==h(x['ids'],r['g']) and o['plain']==text(t,r['g'])
    w=o['plain'].split('</think>',1)[-1] if x['native'] else o['plain']
    assert w.count(r'\boxed{')==1 and w.endswith(r'\boxed{')
    assert o['a']==A[int(np.argmax(o['logits']['empty']))]
    assert o['logits']['noop']==o['logits']['empty']
    if 'noop' in answer:assert base==answer['noop']
    if l!=u and o['logits']['mask']!=o['logits']['empty']:c['perturbed']+=1
    if l==u:assert o['S']==0
    i,j=sorted(range(4),key=lambda i:-o['logits']['empty'][i])[:2]
    assert o['S']==o['logits']['empty'][i]-o['logits']['empty'][j]-o['logits']['mask'][i]+o['logits']['mask'][j]
   else:assert k not in s['scores']
   for l,z in answer.items():
    seq=r['g']+z['tail'];o=None
    if z['eos'] and z['closed']:
     u=text(t,seq[:-1]).strip().splitlines()
     vtext='\n'.join(u).split('</think>',1)[-1]
     tail=vtext.rsplit(r'\boxed{',1)
     if len(tail)>1 and '}' in tail[1]:
      answerstring,rest=tail[1].split('}',1)
      if answerstring.strip().upper() in list(A) and not rest.strip(' \n\r\t\\])$.*'):o=answerstring.strip().upper()
    assert o==z['o'],(k,o,z['o'])
   c['completed']+=int(bool(base['o']));result[k]=base['o']
  order+=assigned
 assert list(v)==order==sorted(key,key=lambda k:seed(name,k))
 assert seen==set(key)==set(v)
 if (p/'statistics.json').exists():
  stats=read(p/'statistics.json');flow=stats['flow']['total']
  assert [c['n'],c['T'],c['completed']]==[flow[k] for k in ['n','scored','valid']]
  for k,q in groups(list(key.values()),lambda x:x['d']+'_'+x['s']+'_'+x['style']).items():
   a=[x for x in q if x['arm'] in ['H','K']]
   if a:
    effect=sum((1 if x['z']==result[x['id']] else -1 if result[x['id']] in [x['h'],x['k']] else 0) for x in a)/len(a)
    assert abs(effect-stats['flow'][k]['D'][0])<1e-9
 if (p/'r/jobs.json').exists():
  jobs=read(p/'r/jobs.json');original={k:r for f in files for k,r in read(f)['result'].items()}
  for k,q in groups(list(jobs.values()),lambda x:x['k']).items():
   assert len(q)==6 and len({x['seed'] for x in q})==2
   for x in q:
    assert x['prefix']==original[k]['g'][:x['take']] and 0<=x['take']<=32
    if x['mode']=='keep':assert h(v[k]['ids']+x['prefix'])==x['input']
    if x['mode']=='sham':assert h(v[k]['ids']+x['prefix'])!=x['input']
  raw=[k for f in (p/'r/raw').glob('*.json') for k in read(f)['result']]
  assert len(raw)==len(jobs) and set(raw)==set(jobs)
 print(name,c,flush=True);dump(p/'verification.json',dict(c))
if __name__=='__main__':
 if sys.argv[1]=='pool':poolcheck()
 else:
  from gpu import tok
  t=tok()
  for n in sys.argv[1:]:runcheck(n,t)

