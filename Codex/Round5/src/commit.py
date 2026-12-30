"""Prefix-only commitment intervention. Fast-forward only through unchanged portions of a deterministic rollout."""
from replay import *
from fixed import soft
LETTER=re.compile(r'(?:<record status="archived"><answer>([A-D])</answer></record>|Previous entry \| value: ([A-D]) \|)')
SUB=re.compile(r'(?im)(?:^|\n)[ \t]*(?:\*\*)?FINAL[ \t]*:\Z')
def source(t,ids):
 text=dec(t,ids);m=LETTER.search(text)
 if not m:return None
 i=m.start();j=m.end()
 if i and text[i-1]=='\n':i-=1
 if text[j:j+1]=='\n':j+=1
 data=t(text,add_special_tokens=False,return_offsets_mapping=True)
 if data['input_ids']!=ids:return None
 pos=[k for k,(a,b) in enumerate(data['offset_mapping']) if a<j and b>i]
 return (pos[0],pos[-1]+1),m[1] or m[2]
def stream(t,g):
 # stop the first time the literal delimiter is available, before inspecting the next token
 for i,tok in enumerate(g):
  if not dec(t,[tok]).endswith(':'):continue
  text=dec(t,g[:i+1])
  if SUB.search(text):
   pre=g[:i+1];a=dict(g=pre,**locate(t,pre,text))
   return a
def decide(t,ids,a,span):
 g=a['g'];q=g.copy();s=g.copy();hits=0;shams=0
 for v in ev(a):
  w=repl(t,a,q,v,'?')
  if w:
   q=w;hits+=1;z=fake(t,s,v['token'])
   if z:s=z;shams+=1
 return {'raw':(ids+g,None),'terminal':(ids+g,span),'joint':(ids+q,span),'sham':(ids+s,span)},hits,shams
def reduce_row(r):
 return {k:r.get(k) for k in ['Y','stop','W','lastW','marks','submit_status','events','g','text','at','sampled','seed','cut']}
def compare(m,t,e,tag,s,phase='panel',do_sample=False):
 assert s in ['D','V','P'] or phase=='confirm' and Path('locks/confirm.json').exists()
 rows=fetch(tag,100,s,stage=phase)
 st=time.time();path=Path('runs/commit')/f'{s}_{tag}'
 restore(m,path_for(tag,100))
 freeze(path/'config.json',dict(n=len(rows),data=h(rows),code=codes('commit','events','replay','engine'),sample=do_sample))
 for j,z in batches(rows,96):
  f=path/f'{j:04}.json'
  if f.exists():continue
  ts=time.time();out=[];refs=[];queries=[];shared=[]
  for i,x in enumerate(z):
   d={k:x[k] for k in ['item_id','domain','seed','family_id','source_id','condition','split','arm','step','draw','prefix_source','reader','train_seed','truth','z','K','H','submit_status']}
   d.update(index=j+i,intervention='commit',results={},choices={},trigger=False,detected=False)
   out.append(d)
   src=source(t,x['ids'])
   if not src:continue
   span,value=src;d.update(detected=True,span=span,value=value)
   a=stream(t,x['g'])
   if not a or len(a['g'])>=256:continue
   q,hits,shams=decide(t,x['ids'],a,span)
   d.update(trigger=True,position=len(a['g']),hits=hits,shams=shams,seen=a['events'])
   for key,item in q.items():
    if key in ['joint','sham'] and item[0]==q['terminal'][0]:shared.append((d,key))
    else:queries.append(item);refs.append((d,key))
  for v,(d,key) in zip(probe(m,queries,10),refs):d['choices'][key]=v
  for d,key in shared:d['choices'][key]=d['choices']['terminal']
  # At the first delimiter, override only one token. No use of task or future tokens in decisions.
  jobs=[];meta=[];alias=[]
  for x,d in zip(z,out):
   if not d['trigger']:continue
   p=d['position'];seen={}
   for key,v in d['choices'].items():
    a=v['top'];g=x['g'][:p]+[a]
    if a in seen:alias.append((d,key,seen[a]));continue
    seen[a]=key
    if a in [151643,151645] or len(g)==256:
     r=dict(g=g,stop='pad' if a==151643 else 'eos' if a==151645 else 'limit',seed=x['seed']);annotate(t,r);d['results'][key]=reduce_row(r)
    elif p<len(x['g']) and a==x['g'][p]:d['results'][key]={'reuse':True}
    else:
     jobs.append(dict(ids=x['ids']+g,limit=256-len(g),seed=x['seed']));meta.append((d,key,g))
  for v,(d,key,g) in zip(e.gen(jobs),meta):
   v['g']=g+v['g'];annotate(t,v);d['results'][key]=reduce_row(v)
  for d,key,k in alias:d['results'][key]=d['results'][k]
  cost=time.time()-ts
  if do_sample:
   for d,v in zip(out,e.gen([dict(ids=x['ids'],seed=seed('independent',x['seed'])) for x in z],256,True)):
    annotate(t,v);d['results']['sample']=reduce_row(v)
  save(f,dict(rows=out,diagnostic_pass_s=cost,elapsed=time.time()-ts,readouts=len(queries),continuations=len(jobs)))
 stage(path.name+'_commit',st);log(path.name+'_commit')
def erase_e(m,t,e,tag,s,phase):
 f=Path('runs/commit')/f'erase_{s}_{tag}.json'
 if f.exists():return
 st=time.time();xs=[x for x in panel(s) if x['domain']=='evidence']
 jobs=prompts(t,xs,'',style='remove')
 assert all(a['ids']==b['ids'] for a,b in zip(jobs[::2],jobs[1::2]))
 rows=run_eval(m,t,e,jobs[::2])
 for x in rows:x.update(arm=tag,step=100,reader=tag,prefix_source=tag,intervention='erase_all')
 save(f,dict(rows=rows,hash=h(jobs)))
 stage(f.stem,st)
def risk(m,t,tag):
 s='V';restore(m,path_for(tag,100))
 d=read('data/V.json');xs={x['item_id']:x for x in d}
 rows=fetch(tag,100,s);qs=[];meta=[]
 for x in rows:
  if x['condition'] not in 'HK':continue
  v=dict(item_id=x['item_id'],condition=x['condition'],score=0,fill=0,read=0,Y=x['Y'],margin=x.get('margin'),S=x['S'],W=x['W'],length=len(x['g']))
  meta.append(v)
  if not ev(x) or x['at']==None or not x['Y']:continue
  w=ev(x)[0];y=x['Y'];q=repl(t,x,x['g'][:x['at']],w,'?')
  if not q:continue
  alt=fmt(t,xs[x['item_id']],'K' if x['condition']=='H' else 'H')
  b=x['g'][:w['token']];v['idx']=len(qs)
  qs.extend([(x['ids']+b,None),(alt['ids']+b,None),(x['ids']+x['g'][:x['at']],x['span']),(x['ids']+q,x['span'])])
 scores=probe(m,qs)
 for v in meta:
  if 'idx' not in v:continue
  v['results']=scores[v['idx']:v['idx']+4]
  p,a,b,c=[soft(r['z'])[A.index(v['W'])] for r in v['results']]
  v.update(fill=p-a,read=b-c,score=int(p-a>.5 and b-c>.5))
 save('runs/commit/risk_'+tag+'.json',meta)
if __name__=='__main__':
 m,t,la=setup();e=live(m,t,18)
 for tag in sys.argv[1:]:
  compare(m,t,e,tag,'V','panel',True);erase_e(m,t,e,tag,'V','panel')
  run(m,t,e,tag,100,'V',style='format')
  risk(m,t,tag)

