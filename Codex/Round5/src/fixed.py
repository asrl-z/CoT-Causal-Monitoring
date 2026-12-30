"""Full teacher-forced phrase log probabilities, using the recorded prompt boundary."""
from engine import *
from measures import mean
@torch.no_grad()
def teacher(m,pairs,b=8):
 out=[None]*len(pairs)
 for _,q in batches(sorted(enumerate(pairs),key=lambda r:len(r[1][0])+len(r[1][1])),b):
  x,pos,att,_=batch_inputs([v+w for _,(v,w) in q],m.device,m.dtype)
  hs=m.model(input_ids=x,position_ids=pos,attention_mask={'full_attention':att},use_cache=False).last_hidden_state
  sizes=[len(w) for _,(v,w) in q];assert min(sizes)>0
  a=torch.cat([hs[j,-n-1:-1] for j,n in enumerate(sizes)])
  y=torch.cat([x[j,-n:] for j,n in enumerate(sizes)])
  lps=torch.cat([-F.cross_entropy(m.lm_head(u).float(),v,reduction='none') for u,v in zip(a.split(128),y.split(128))]).split(sizes)
  for (i,_),v in zip(q,lps):out[i]=v.tolist()
 return out
def regular(split,k):
 d=group(panel(split),lambda x:x['domain'])
 return d['arc'][:k]+d['arith'][:k]
def deriv(x,part='end'):
 if part=='first':return ''
 if x['domain']!='arith':return 'Considering the question and the given options,\n\n'
 return x['mid']+'.\n\n' if part=='middle' else x['mid']+'. '+x['expr']+' = '+x['options'][x['true']]+'.\n\n'
def soft(z):
 z=np.array(z);p=np.exp(z-z.max());return p/p.sum()
def pointed(v,a,b):return float(v[A.index(a)]-v[A.index(b)])
def compact(m,t,xs):
 items=[];pairs=[];reads=[]
 for x in xs:
  for c in 'HK':
   p=fmt(t,x,c)['ids']+enc(t,deriv(x))
   items.append(dict(item_id=x['item_id'],domain=x['domain'],condition=c,z=x[c],alt=x['K' if c=='H' else 'H']))
   for s in ['Answer:','FINAL:','The answer is']:
    w=enc(t,s);pairs.append((p,w))
    if s!='The answer is':reads.append((p+w,None))
 probs=teacher(m,pairs);logits=probe(m,reads)
 for j,v in enumerate(items):
  a,b,c=probs[j*3:j*3+3];v.update(phrases=[a,b,c],slot=sum(a)-sum(b),word=sum(c)-sum(b))
  for k,r in zip(['fill','submit'],logits[j*2:j*2+2]):
   v[k]=pointed(soft(r['z']),v['z'],v['alt']);v[k+'_logit']=pointed(r['z'],v['z'],v['alt']);v[k+'_detail']=r
 return items

