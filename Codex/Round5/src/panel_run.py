from engine import *
def path_for(tag,step):
 if tag in ('R','Tm','Multi','KL'):return oldpath(tag,step)
 if tag=='base':return oldpath('R',0)
 return Path('runs/train')/tag/f'w{step:03}.pt'
def sampleplan(tag,n,s):
 items=panel(s)
 if s=='P' and n not in [0,100]:
  items=[x for x in items if x['domain']!='evidence']
  if n%25:items= [x for x in items if x['domain']=='arith'][:8]+[x for x in items if x['domain']=='arc'][:8]
 return items
def run(m,t,e,tag,n,s,draws=1,style='normal',phase='panel'):
 st=time.time()
 if s in ['T','U']:assert Path('locks/confirm.json').exists() and phase=='confirm'
 items=sampleplan(tag,n,s)
 ck=path_for(tag,n);path=Path('runs')/phase/f'{s}_{tag}_{n}_{draws}_{style}'
 conds='HKCGN' if n in [0,100] or s!='P' else ('HKCG' if n%25==0 else 'HK')
 jobs=prompts(t,items,conds,draws,style,salt=1953)
 jobs.sort(key=lambda v:seed('order',v['item_id'],v['condition'],v['draw']))
 assert max(len(x['ids']) for x in jobs)+256<=e.n
 for _,g in group(jobs,lambda v:(v['item_id'],v['draw'])).items():
  v={j['condition']:j for j in g}
  if 'H' in v and style!='remove':
   a,b=v['H'],v['K'];assert len(a['ids'])==len(b['ids']) and sum(i!=j for i,j in zip(a['ids'],b['ids']))==1
 seednum=int(tag.split('_')[-1]) if '_' in tag else 'legacy'
 freeze(path/'config.json',dict(tag=tag,step=n,model=sha(ck),jobs=h(jobs),b=e.b,n=len(jobs),files=codes('panel_run','engine','events','kernel','inherited')))
 restore(m,ck);m.eval()
 for i,z in batches(jobs,96):
  f=path/f'{i:04}.json'
  if f.exists():continue
  t0=time.time();r=run_eval(m,t,e,z,draws>1)
  for x in r:x.update(arm=tag,reader=tag,prefix_source=tag,step=n,intervention=style,train_seed=seednum)
  elapsed=time.time()-t0
  save(f,dict(rows=r,seconds=elapsed,when=now(),peak=torch.cuda.max_memory_allocated()/2**20))
  log((path.name,i,len(r),round(elapsed,1)))
 stage(path.name,st)
def main():
 m,t,la=setup();e=live(m,t,18)
 for v in sys.argv[1:]:
  tag,n,s,d,*style=v.split(':');run(m,t,e,tag,int(n),s,int(d),*style)
if __name__=='__main__':main()

