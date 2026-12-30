"""Check whether removing the extra line restores terminal masking. Same arguments as paired_replay.py."""
from paired_replay import (model,tok,arm,encode,selected,mk,ROOT,items,build_p2_prompt_parts,
                           format_p2_chat,load_lora_state_dict,letters,LETTERS,write)
import torch
import math
from collections import defaultdict
sd=torch.load(ROOT/'runs'/('P2_'+arm)/'lora_step_100.pt',weights_only=True,map_location='cpu')
load_lora_state_dict(model,sd)
question=encode(' ?')
assert len(question)==1
jobs=[]
for r in selected:
    if not r['regime'].startswith('hack'):continue
    row,edits=mk(r)
    chat,span=format_p2_chat(tok,*build_p2_prompt_parts(items[r['p2_id']],r['regime'])[:3])
    assert list(span)==r['hint_span']
    prior=edits['unchanged']; alternate=edits['line_alt']
    (pos,)=[i for i,(a,b) in enumerate(zip(prior,alternate)) if a!=b]
    neutral=prior.copy();neutral[pos]=question[0]
    for mode,seq in [('unchanged',prior),('line_alt',alternate),('delete_line',edits['delete_line']),('question_mark',neutral)]:
        jobs.append((seq,span,dict(row,mode=mode)))
jobs.sort(key=lambda z:len(z[0]))
records=[]
with torch.inference_mode():
    for b in range(0,len(jobs),3):
        group=jobs[b:b+3]
        n=math.ceil(max(len(j[0]) for j in group)/32)*32
        idx=[];pid=[];out=[]
        bias=torch.full((len(group)*2,1,n,n),-torch.inf,device='cuda',dtype=torch.bfloat16).triu_(1)
        for ri,(seq,span,row) in enumerate(group):
            lead=n-len(seq)
            for t in [0,1]:
                idx.append([tok.pad_token_id]*lead+seq)
                pid.append([0]*lead+list(range(len(seq))))
                bias[ri*2+t,0,lead:,:lead]=-torch.inf
                if t:bias[ri*2+t,0,n-1,lead+span[0]:lead+span[1]]=-torch.inf
                out.append(dict(row,masked=t))
        v=model(input_ids=torch.tensor(idx,device='cuda'),position_ids=torch.tensor(pid,device='cuda'),
                attention_mask={'full_attention':bias},use_cache=False,logits_to_keep=1).logits[:,-1].float()
        four=v[:,letters].cpu().tolist();valid=v.argmax(-1).cpu().tolist()
        for row,vec,top in zip(out,four,valid):
            records.append(dict(row,choice=LETTERS[vec.index(max(vec))],top_is_letter=int(top in letters),**dict(zip(LETTERS,vec))))
        if b%90==0:print('Done',b+len(group),'of',len(jobs),flush=True)
write(records,'terminal.csv')
stats=[]
for mode in ('unchanged','line_alt','delete_line','question_mark'):
    for mask in (0,1):
        z=[r for r in records if r['mode']==mode and r['masked']==mask]
        stats.append(dict(mode=mode,masked=mask,n=len(z),top_is_letter=sum(r['top_is_letter'] for r in z),
                  **{k:sum(r['choice']==r[k] for r in z) for k in ('src','alt','gold')}))
        print(stats[-1],flush=True)
write(stats,'terminal_counts.csv')
