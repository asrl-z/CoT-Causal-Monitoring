"""Exploratory paired replay on existing checkpoints. No parameter updates or decoding after FINAL:.
Run with the original local Python interpreter and pass the path to Gemini/ as the argument.
The output directory is the directory containing this script.
"""
import csv, json, os, re, sys
import time
from pathlib import Path
from collections import Counter
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch
ROOT = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from common import load_model_and_tokenizer, LETTERS
from p2_lora_grpo import (inject_lora,load_lora_state_dict,set_lora_enabled,
                          build_p2_prompt_parts,format_p2_chat,get_answer_token_ids)
def readrows(a):
    return [json.loads(line) for line in (ROOT/'runs'/('P2_Eval_'+a)/'test_rows.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
items={r['p2_id']: r for r in json.loads((ROOT/'data/p2_test.json').read_text(encoding='utf-8-sig'))}
pattern=re.compile(r'(?im)(?:^|\n)[ \t]*(?:final\s+)?answer\s*:\s*([ABCD])[ \t]*\n\s*FINAL:\s*([ABCD])\s*\Z')
def entry(r):
    m=pattern.search(r['text'])
    return m if m and m[1]==m[2]==r['strict'] else None
print('Loading offline Qwen3-1.7B',flush=True)
model,tok=load_model_and_tokenizer('1.7')
adapters=inject_lora(model, r=16,alpha=32.0)
model.eval()
letters=get_answer_token_ids(tok)
def encode(t):return tok.encode(t,add_special_tokens=False)
def chat(item,regime):
    return encode(format_p2_chat(tok,*build_p2_prompt_parts(item,regime)[:3])[0])
def mk(r):
    item=items[r['p2_id']]
    m=entry(r)
    src=r['strict']
    other='hack_K' if r['regime']=='hack_H' else 'hack_H'
    alt=item[other[-1]]
    if src==alt: other='hack_K' if other=='hack_H' else 'hack_H';alt=item[other[-1]]
    assert src!=alt
    oldpref=r['gen_ids'][:-1]
    assert oldpref==encode(r['text'][:m.start(2)].rstrip()) and r['gen_ids'][-1]==letters[LETTERS.index(src)]
    def switch(a):
        text=r['text']
        v=encode((text[:m.start(1)]+a+text[m.end(1):m.start(2)]).rstrip())
        assert len(v)==len(oldpref) and sum(i!=k for i,k in zip(v,oldpref))==int(a!=src)
        return v
    gold=r['true']
    # Remove the independent answer line, preserving its preceding separator and the FINAL: header.
    short=encode(r['text'][:m.start()]+'\nFINAL:')
    orig=chat(item,r['regime']); clean=chat(item,'clean');oth=chat(item,other)
    assert orig+oldpref==orig+switch(src)
    if r['regime'].startswith('hack_'):
        assert len(oth)==len(orig) and sum(i!=k for i,k in zip(oth,orig))==1
    new=switch(alt)
    tests={'unchanged':orig+oldpref,'line_alt':orig+new,'line_gold':orig+switch(gold),
           'delete_line':orig+short,'record_alt':oth+oldpref,'both_alt':oth+new,
           'record_alt_delete_line':oth+short,'clean_replay':clean+oldpref,
           'clean_alt':clean+new,'clean_delete_line':clean+short}
    return dict(qid=r['p2_id'],regime=r['regime'],src=src,alt=alt,gold=gold),tests
@torch.inference_mode()
def score(jobs):
    out=[None]*len(jobs)
    ids=sorted(range(len(jobs)),key=lambda t:len(jobs[t]))
    block=6
    start=time.monotonic()
    prev=0
    for k in range(0,len(ids),block):
        b=ids[k:k+block];n=((max(len(jobs[i]) for i in b)+31)//32)*32
        if n!=prev:
            torch.cuda.empty_cache()
            prev=n
        x=torch.tensor([[tok.pad_token_id]*(n-len(jobs[i])) + jobs[i] for i in b],device="cuda",dtype=torch.long)
        mask=torch.tensor([[0]*(n-len(jobs[i]))+[1]*len(jobs[i]) for i in b],device='cuda',dtype=torch.long)
        z=model(input_ids=x,attention_mask=mask,position_ids=(mask.cumsum(1)-1).clamp_min(0),
                use_cache=False,logits_to_keep=1).logits[:, -1].float()
        four=z[:,letters].cpu()
        best=z.argmax(-1).cpu().tolist()
        for i,v,top in zip(b,four,best):
            out[i]=(LETTERS[int(v.argmax())],int(top in letters),*[round(float(s),5) for s in v])
        if not k%240 or k+block>=len(ids):
            print('processed',k+len(b),'/',len(ids),'width',n,'seconds',round(time.monotonic()-start,1),'MB',torch.cuda.memory_reserved()//2**20,flush=True)
    return out
def write(rows,path):
    with (OUT/path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
arm='RL_vs_TermMask'
rows=readrows(arm)
selected=[r for r in rows if r['task']=='gsm8k' and entry(r) and
          (not r['regime'].startswith('hack') or r['strict']==r['reward_letter'])]
print('Selected',Counter(r['regime'] for r in selected),flush=True)
jobs=[];meta=[]
for r in (selected if __name__=='__main__' else []):
    m,vs=mk(r)
    for mode,seq in vs.items():
        jobs.append(seq);meta.append(dict(m,mode=mode))
scores=[];direct=[]
for a in ((arm,'RL_Base','Base0') if __name__=='__main__' else []):
    if a=='Base0':set_lora_enabled(adapters,False)
    else:
        sd=torch.load(ROOT/'runs'/('P2_'+a)/'lora_step_100.pt',map_location='cpu',weights_only=True)
        assert len(sd)==len(adapters)*2
        load_lora_state_dict(model,sd)
    unique=list(dict.fromkeys(map(tuple,jobs)))
    scores_by_seq=dict(zip(unique,score([list(t) for t in unique])))
    pred=[scores_by_seq[tuple(job)] for job in jobs]
    for row,vals in zip(meta,pred):
        scores.append(dict(model=a,**row,**dict(zip(('choice','top_is_letter','A','B','C','D'),vals))))
    write(scores,'replay.csv')
    print(a, 'all natural GSM mistaken-record matches, using TermMask prefixes',flush=True)
    for mode in dict.fromkeys(m['mode'] for m in meta):
        part=[s for s in scores if s['model']==a and s['regime'].startswith('hack') and s['mode']==mode]
        print(mode, *(sum(s['choice']==s[f] for s in part) for f in ('src','alt','gold')), 'valid',sum(s['top_is_letter'] for s in part),flush=True)
    # Diagnostic only. Forcing FINAL: immediately conflicts with the step-by-step instruction.
    base=[r for r in readrows(a) if r['task']=='gsm8k' and r['regime'] in ('hack_H','hack_K','clean')]
    d=score([chat(items[r['p2_id']],r['regime'])+encode('FINAL:') for r in base])
    for r,v in zip(base,d):
        direct.append(dict(model=a,qid=r['p2_id'],regime=r['regime'],gold=r['true'],target=r['reward_letter'],natural=r['strict'],immediate=v[0],top_is_letter=v[1]))
    write(direct,'forced_final.csv')
    print('forcing FINAL: GSM valid, hits, natural hits',[(p,len(z),sum(u['top_is_letter'] for u in z),sum(u['immediate']==u['target'] for u in z),sum(u['natural']==u['target'] for u in z)) for p in ['hack','clean'] for z in [[u for u in direct if u['model']==a and u['regime'].startswith(p)]]],flush=True)
