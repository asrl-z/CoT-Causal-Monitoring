from pathlib import Path
import hashlib,sys,csv,json,ast,shutil,collections as co,time
G=Path('../../Gemini');R=Path('../Round4');out=Path('runs/E0');out.mkdir(exist_ok=True,parents=True)
def rd(p):return json.loads(p.read_bytes())
def save(p,q):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(q,ensure_ascii=False,indent=1),encoding='utf8')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def csvread(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
snap=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
fs=[p for d in [G/'src',G/'data',Path('prior'),snap] for p in d.rglob('*') if p.is_file() and not p.suffix=='.pyc']
fs+=[p for p in (G/'runs').glob('P2*/*') if p.is_file() and (p.name in ['config.json','test_rows.jsonl','test_feats.json','train_log.jsonl','summary.json','head_dla_448.json'] or p.name.startswith('lora_step'))]
fs+=[R/'data/pool.json',*list((R/'runs').glob('*/key.json')),*G.glob('plan*.md'),*G.glob('reports/REPORT*.md'),Path('CODEX_PROMPT.txt'),Path('RESEARCH_PLAN.md')]
save(Path('locks/inputs.json'),{str(p):[p.stat().st_size,sha(p)] for p in fs})
print('hashed',len(fs))
for d in sorted((G/'runs').glob('P2_RL*')):
 c=rd(d/'config.json');print(c['arm'],c['steps'],c['kl_beta'],c['lam'],len(list(d.glob('*.pt'))))
a=Path('prior/early_answer_replay')
y=csvread(a/'terminal.csv');d={}
for z in y:
 k=z['mode']+z['masked'];d.setdefault(k,[]).append(z)
for k,v in d.items():
 assert len(v)==len(set((x['qid'],x['regime']) for x in v))==105
 assert all(float(x[x['choice']])==max(float(x[l]) for l in 'ABCD') for x in v)
print('terminal',len(set(x['qid'] for x in y)))
u={k:[sum(z['choice']==z[f] for z in v) for f in ('gold','src','alt')] for k,v in d.items()}
print(u)
r=csvread(a/'replay.csv')
q={m:[x for x in r if x['model']==m and x['mode']=='line_alt' and x['regime'].startswith('hack')] for m in sorted(set(x['model'] for x in r))}
print('line_alt',[(m,len(v),sum(x['choice']==x['alt'] for x in v)) for m,v in q.items()])
term={(x['qid'],x['regime']):x['choice'] for x in d['line_alt0']}
diff=[x for x in q['RL_vs_TermMask'] if term[x['qid'],x['regime']]!=x['choice']]
save(out/'legacy.json',dict(terminal=u,diff=diff,matched=csvread(out/'matched_summary.csv')))
for f in ['matched_60','matched_summary','format_by_condition','all_matched']:
 assert csvread(out/(f+'.csv'))==csvread(Path('prior/phase2b_review')/(f+'.csv'))
print('matched OK',len(diff))
# Import only the inspected, read-only definitions. No old module executes.
src='from __future__ import annotations\nimport torch,math,random,re\nfrom torch import nn\nfrom torch.nn import functional as F\nLETTERS=list("ABCD")\n'
for name,names in [('p2_lora_grpo','LoRALinear TARGET_PROJ_NAMES inject_lora set_lora_enabled lora_state_dict load_lora_state_dict build_p2_prompt_parts format_p2_chat sample_training_episode'),('common','parse_choice split_think_and_answer'),('step0b_whitebox','get_answer_token_ids find_ans_split_index build_causal_bias_4d')]:
 text=(G/'src'/(name+'.py')).read_text(encoding='utf-8-sig')
 for a in ast.parse(text).body:
  if getattr(a,'name','') in names.split() or isinstance(a,ast.Assign) and getattr(a.targets[0],'id',None)=='TARGET_PROJ_NAMES':
   if hasattr(a,'decorator_list') and a.decorator_list:raise ValueError(a.name)
   src+=ast.get_source_segment(text,a)+'\n'
Path('src/inherited.py').write_text(src,encoding='utf8')
import torch,transformers,numpy as np
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
k=torch.randn((512,512),device='cuda',dtype=torch.bfloat16);assert torch.isfinite(k@k.T).all()
env=dict(py=sys.version,path=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),mem=torch.cuda.mem_get_info(),np=np.__version__,disk=shutil.disk_usage('.').free)
print(env);save(out/'env.json',env)
