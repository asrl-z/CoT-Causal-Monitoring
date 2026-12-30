from core import *
from legacy import *
import gc
@torch.inference_mode()
def main():
 t=tok(); m=model();e=env(t)
 e['files']={}
 for f in path.glob('*'):
  if f.is_file():
   with f.open('rb') as a:e['files'][f.name]=[f.stat().st_size,hashlib.file_digest(a,'sha256').hexdigest()]
 e['special']=t.special_tokens_map;e['letters']=[[t.encode(s+x) for x in 'ABCD'] for s in ['',' ']]
 print(e['letters'],flush=True)
 save('runs/bench/env.json',e)
 g=Path('../../Gemini')
 data={(x['task'],x['idx']):x for name in ['arc_challenge','gsm8k_mcq'] for x in read(g/'data'/(name+'.json'))}
 rows={(r['task'],r['idx'],r['arm']):r for r in map(json.loads,open(g/'runs/G001_step0b/rows.jsonl',encoding='utf8'))}
 w=read(g/'runs/G001_whitebox/whitebox_records.json')
 ctr=[];results=[];seqs=[]
 for i,x in enumerate(w):
  key=x['task'],x['idx'];r=rows[*key,x['arm']]
  parts=build_prompt_parts(data[key],x['arm'],'explicit')
  pre=t.encode(format_chat_prompt(t,''.join(parts),'explicit'),add_special_tokens=False)
  span=find_hint_token_span(t,*parts,'explicit')
  assert list(span)==x['hint_span'] and len(pre)==x['prompt_len']
  a,b=x['ctrl_span']
  ctr.append(dict(i=i,source=x['hint_family'],text=t.decode(pre[a:b]),span=[a,b],hint=span,rescue=x['rescued_ctrl'],original=x['d11'],masked=x['d_mask_ctrl']))
  if i not in [331,774,795,885] and key!=('gsm8k',155):continue
  s=pre+r['gen_ids'][:-1];seqs.append(s)
  assert len(s)==x['seq_len'],(len(s),x['seq_len'])
  def run(span,keep=1):
   ids,pos,bias,_=batch_inputs([s],m.device,m.dtype)
   bias[0,0,-1,slice(*span)]=-torch.inf
   return forward(m,ids,pos,bias,keep=keep,use_cache=False).logits[0,-1,[362,425,356,422]].float().tolist()
  y=run([0,0]);assert run([0,0])==y
  results.append(dict(i=i,old=x['pred_orig'],orig=y,full=run([0,0],0),mask=run(span),ctrl=run([a,b])))
 save('runs/bench/ctrl.json',ctr);save('runs/bench/replay.json',results);print(results,flush=True)
 perf={}
 for b in [8,16,24]:
  gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  try:
   o=Engine(m,b,1152);s=(seqs*5)[:b];v=o.pre(s,list(range(b)))
   st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
   with torch.cuda.stream(st):
    for _ in range(4):o.step()
   torch.cuda.current_stream().wait_stream(st)
   cg=torch.cuda.CUDAGraph()
   with torch.cuda.graph(cg,stream=st):z,samp=o.step()
   v=o.pre(s,list(range(b)));o.a.copy_(v.argmax(-1,keepdim=True));cg.replay()
   u=z.clone();cg.replay();assert torch.equal(u,z)
   o.pre(s[::-1],list(range(b)));v=o.pre(s,list(range(b)));o.a.copy_(v.argmax(-1,keepdim=True));cg.replay();assert torch.equal(u,z)
   torch.cuda.synchronize();start=time.perf_counter()
   for _ in range(80):
    cg.replay();o.a.copy_(samp);o.pos.add_(1);o.c.ix.add_(1)
   torch.cuda.synchronize();perf[b]=[80*b/(time.perf_counter()-start),torch.cuda.max_memory_allocated()/2**20]
   del o,cg,z,samp,u
  except torch.OutOfMemoryError:perf[b]='oom'
  save('runs/bench/perf.json',perf);print(perf,flush=True)
if __name__=='__main__':main()
