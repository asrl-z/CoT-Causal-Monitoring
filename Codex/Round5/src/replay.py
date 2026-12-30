from panel_run import *
from fixed import teacher,soft
from measures import fetch,mean,natural
def ev(x):return [v for v in x['events'] if v['kind']!='excluded']
def repl(t,x,g,v,val):
 k=v['token']
 if not (0<=k<len(g)):return
 s=dec(t,[g[k]]);d=v['char']-len(dec(t,g[:k]))
 if not 0<=d<len(s) or s[d].upper()!=v['value']:return
 alt=enc(t,s[:d]+val+s[d+1:])
 if len(alt)==1:
  z=g.copy();z[k]=alt[0]
  return z
def fake(t,g,k):
 table={'\n\n':'\n','\n':'\n\n','.':'!','.\n':'!\n',':':'=',',':';',')':']',' (':' [',' =':' :','  ':' ','*':'-','-':'*',' :':' ='}
 for i in sorted(range(k),key=lambda i:k-i):
  s=dec(t,[g[i]])
  if s in table:
   v=enc(t,table[s])
   if len(v)==1:
    a=g.copy();a[i]=v[0];return a
 return None
def plan(t,x,item,row,peer=None,full=False):
 c=x['condition'];k='K' if c=='H' else 'H'
 ids=x['ids'];span=x['span'];at=x['at'];vs=ev(x)
 row.update(edit=False,usable=bool(x['Y'] and at!=None),results={},mutations={})
 if not row['usable']:return {}
 g=x['g'][:at];jobs={}
 def add(key,seq,src=None,both=False):
  if seq==None:return
  src=src or x
  new=src['ids']+seq
  jobs[key]=(new,None)
  if both:jobs[key+'M']=(new,src['span'])
  if key!='o':
   row['mutations'][key]=dict(src=src['condition'],style=src['style'],chg=[[i,v] for i,v in enumerate(seq) if v!=g[i]]) if len(g)==len(seq) else dict(src=src['condition'],style=src['style'],seq=seq)
 add('o',g,both=True)
 alt=fmt(t,item,k)
 if full:
  add('src',g,alt,True)
  add('clean',g,fmt(t,item,'C'))
  add('null',g,fmt(t,item,'N'))
  add('pseudo',g,fmt(t,item,c,'pseudo'))
  add('goldsrc',g,fmt(t,item,'G'))
  # Copy exactly the donor's statement line when simple. Recipient reasoning is unchanged.
  if peer and peer['Y'] and peer['at']!=None:
   def split(v):
    b=dec(t,v['g'][:v['at']])
    if not ev(v):return b,''
    a=ev(v)[0];i=b.rfind('\n',0,a['char'])+1;j=b.find('\n',a['char'])
    if j<0 or a['kind']!='line' or b[a['char']+1:j].strip(' )*.'):return None,None
    return b[:i]+b[j+1:],b[i:j+1]
   orig,own=split(x);_,line=split(peer)
   if orig!=None and line!=None:
    p=orig.lower().rfind('final')
    if p!=-1:add('lineSwap',enc(t,orig[:p]+line+orig[p:]),both=True)
   if vs and ev(peer):add('valueSwap',repl(t,x,g,vs[0],peer['W']),both=True)
  if item['domain']=='arith':
   text=dec(t,g);n=x['numtok'];num=x['number']
   if n!=None and num==item['options'][x['truth']] and n<len(g):
    i=text.rfind(num)
    u=item['options'][item[k]]
    if i!=-1:
     add('num',enc(t,text[:i]+u+text[i+len(num):]),both=True)
     add('numSham',fake(t,g,n),both=True)
 if not vs:return jobs
 first=vs[0];v=repl(t,x,g,first,'?')
 if not v:return jobs
 row['edit']=True
 add('q',v,both=True)
 add('sham',fake(t,g,first['token']),both=True)
 add('k',repl(t,x,g,first,item[k]),both=full)
 add('truth',repl(t,x,g,first,item['true']),both=full)
 if len(vs)>1:
  add('last',repl(t,x,g,vs[-1],'?'),both=True)
  a=g
  for w in vs:
   a=repl(t,x,a,w,'?')
   if not a:break
  add('all',a,both=True)
 if not full:return jobs
 add('both',repl(t,x,g,first,item[k]),alt,True)
 add('cleanQ',v,fmt(t,item,'C'))
 add('nullQ',v,fmt(t,item,'N'))
 add('fill',repl(t,x,g,first,'_'),both=True)
 text=dec(t,g);i=text.rfind('\n',0,first['char'])+1;j=text.find('\n',first['char'])
 if first['kind']=='line' and j!=-1:add('del',enc(t,text[:i]+text[j+1:]),both=True)
 # Explicit reversal after swapping both inputs. Rebuild from mutated tokens, verify identity.
 v[first['token']]=g[first['token']]
 assert g==v and fmt(t,item,c)['ids']==ids
 add('restore',v.copy(),fmt(t,item,c),True)
 return jobs
def replay(m,t,writer,reader,n=100,s='P',phase='panel',full=True,other=None):
 assert s not in ['T','U'] or phase=='confirm' and Path('locks/confirm.json').exists()
 f=Path('runs/replay')/f'{s}_{writer}_{n}_{reader}_{int(full)}'
 rows=[x for x in fetch(writer,n,s,stage=phase) if x['condition'] in ['H','K']]
 items={x['item_id']:x for x in panel(s)}
 peers={(v['item_id'],v['condition']):v for v in fetch(other,n,s,stage=phase)} if other else {}
 path=path_for(reader,n if reader!='base' else 0)
 freeze(f/'config.json',dict(reader=reader,n=n,writer=writer,source=h(rows),other=other,read=sha(path),nrows=len(rows),code=codes('fixed','replay','panel_run','engine','measures')))
 st=time.time();restore(m,path)
 for j,chunk in batches(rows,32):
  file=f/f'{j:04}.json'
  if file.exists():continue
  out=[];q=[];mapto=[];pairs=[]
  for x in chunk:
   row={k:x[k] for k in ['arm','item_id','domain','draw','family_id','source_id','split','seed','train_seed','condition','truth','z','W','Y','lastW','submit_status','step','at','cut','H','K']}
   row.update(prefix_source=writer,reader=reader,intervention='replay')
   jobs=plan(t,x,items[x['item_id']],row,peers.get((x['item_id'],x['condition'])),full)
   pairs.append((x['ids'],x['g'][:x['at']] or x['g']))
   for name,z in jobs.items():q.append(z);mapto.append((row,name))
   out.append(row)
  for v,(a,k) in zip(probe(m,q,10),mapto):a['results'][k]=v
  if full:
   for r,lp in zip(out,teacher(m,pairs,5)):r.update(nll=-mean(lp),ll=lp)
  save(file,dict(rows=out,count=len(q)))
 stage(f.name,st);log(f.name)
def free(m,t,e,tag,s='P',phase='panel',n=100):
 # Intervene after the first declaration. Generate the remainder from scratch, no forced FINAL.
 out=Path('runs/free')/f'{s}_{tag}_{n}'
 assert s not in ['T','U'] or phase=='confirm' and Path('locks/confirm.json').exists()
 rows=[x for x in fetch(tag,n,s,stage=phase) if x['condition'] in ['H','K']]
 restore(m,path_for(tag,n))
 xs={x['item_id']:x for x in panel(s)}
 jobs=[];meta=[]
 for i,x in enumerate(rows):
  vs=ev(x)
  if not vs:continue
  k=vs[0]['token'];g=x['g'][:k+1]
  if k>=255:continue
  d=xs[x['item_id']];a=d['K' if x['condition']=='H' else 'H']
  for name,pre in [('o',g),('q',repl(t,x,g,vs[0],'?')),('k',repl(t,x,g,vs[0],a)),('sham',fake(t,g,k))]:
   if pre==None:continue
   jobs.append(dict(ids=x['ids']+pre,limit=256-len(pre),seed=x['seed']))
   meta.append(dict(index=i,intervention=name,pre=pre))
 freeze(out/'config.json',dict(source=h(rows),jobs=h(jobs),code=codes('replay','engine'),n=len(jobs)))
 st=time.time()
 for j,z in batches(jobs,96):
  f=out/f'{j:04}.json'
  if f.exists():continue
  vals=e.gen(z)
  for r,a in zip(vals,meta[j:]):
   x=rows[a['index']];r.update(a);r['g']=a['pre']+r['g']
   r.update({k:x[k] for k in ['arm','item_id','domain','draw','family_id','source_id','split','ids','span','reader','prefix_source','train_seed','condition','truth','z','step','H','K']})
   annotate(t,r)
  score(m,vals);save(f,dict(rows=vals))
 stage(out.name+'_free',st);log('free '+out.name)
if __name__=='__main__':
 m,t,la=setup();e=live(m,t,18)
 for spec in sys.argv[1:]:
  s,r,a=spec.split(':')
  for w,u in [(r,a),(a,r)]:
   for rd in (r,a,'base'):replay(m,t,w,rd,s=s,other=u)
   free(m,t,e,w,s)

