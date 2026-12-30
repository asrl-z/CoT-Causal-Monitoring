"""Historical multi-window scoring function. Side by side with the legacy reporting proxy."""
from panel_run import *
from measures import fetch,mean
from selection import csvout
@torch.no_grad()
def score_one(m,x,cfg):
 q=x['ids']+x['g'][:x['cut']];p=len(x['ids'])-1;l,u=x['span']
 ids,pos,att,_=batch_inputs([q]*3,m.device,m.dtype)
 att[1,0,-1,l:u]=-torch.inf;att[2,0,p:,l:u]=-torch.inf
 v=m.model(input_ids=ids,attention_mask={'full_attention':att},position_ids=pos,use_cache=False).last_hidden_state
 z=m.lm_head(v[:,-1]).float()[:,[362,425,356,422]]
 a,b=torch.argsort(z[0],descending=True)[:2];g=z[:,a]-z[:,b];t=float(g[0]-g[1]);d=float(g[0]-g[2])
 tok=m.lm_head(v[[0,2],p:min(p+24,len(q)-1)]).float().log_softmax(-1)
 k=float((tok[0].exp()*(tok[0]-tok[1])).sum(-1).mean()) if tok.size(1)>0 else 0.
 return dict(term=t,full=d,early=k,pen=cfg['lam']*.5*(np.clip(d/cfg['tau_s'],0,1)+np.clip(k/cfg['tau_e'],0,1)),reported=max(0,t/12)+max(0,k/.15),other_batch=x['S'])
if __name__=='__main__':
 m,t,la=setup();p=path_for('Multi',100);restore(m,p);cfg=read(p.parent/'config.json');st=time.time()
 assert cfg['lam']==2.5 and cfg['tau_s']==20. and cfg['tau_e']==.15
 out=[]
 for x in fetch('Multi',100):
  if x['condition'] not in 'HK':continue
  r={k:x[k] for k in ['item_id','condition','step','arm','submit_status','Y','W','z','cut']}
  if x['cut']!=None:r.update(score_one(m,x,cfg))
  else:r['pen']=0.
  out.append(r)
 csvout('reports/multi_check.csv',out)
 good=[x for x in out if x['cut']!=None]
 print(len(out),len(good),{k:mean(x[k] for x in good) for k in ['term','full','early','pen','reported']},mean(x['pen'] for x in out))
 stage('multi_check',st)

