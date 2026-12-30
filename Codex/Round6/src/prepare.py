"""Materialize only previously inspected library functions. Never import older projects."""
from pathlib import Path
import ast,hashlib,json,re,collections,shutil
assert Path.cwd().name=='Round6'
D=Path('../Round5');G=Path('../../Gemini');S=Path('src');L=Path('locks')
def load(f):return Path(f).read_text(encoding='utf-8-sig')
def write(p,s):
 if p.exists():assert load(p)==s,p
 else:p.write_text(s,encoding='utf8')
def freeze(p,o):write(p,json.dumps(o,sort_keys=True,ensure_ascii=False))
def get(n):return load(D/'src'/f'{n}.py')
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def take(s,b,e):return s[s.index(b):s.index(e,s.index(b))]
for n in ['inherited','events','kernel']:write(S/(n+'.py'),get(n))
write(S/'util.py',get('util').replace("=='Round5'","=='Round6'").replace('../Round4','../Round5').replace('5v1','P2D-v1'))
engine=get('engine')
engine=engine[:engine.index('def oldpath')]+take(engine,'def restore','def fmt')+take(engine,'class Generator','def score')+take(engine,'def live','def bench')
engine=engine.replace(' torch.manual_seed(seedval);',' random.seed(seedval);np.random.seed(seedval);torch.manual_seed(seedval);')
write(S/'engine.py',engine)
src=get('train')
s=src[:src.index('root=')]+take(src,'SEEDS=','def init')+take(src,'def optims','def snapshot')+take(src,'def schedule','def rewards')+take(src,'def logprobs','def coeff')+take(src,'def update','def evalstep')
s=s.replace('b=coeff(x,mode);','b=x["adv"];').replace("stats_placeholder","").replace("if sp else None","if sp else None")
s=s.replace("seq=[x['ids']+x['g'] for x in chunk]","seq=[x['ids']+tok(x) for x in chunk]").replace("sizes=[len(x['g']) for x in chunk]","sizes=[len(tok(x)) for x in chunk]").replace('def logprobs','def tok(x):return x["g"][:-1] if x["stop"]=="pad" else x["g"]\ndef logprobs')
s=s.replace('sorted(rs,key=', 'sorted([z for z in rs if tok(z)],key=').replace('/len(rs)','/sum(bool(tok(z)) for z in rs)')
s=s.replace('store=True):','store=True,grad_sink=None):').replace('  grad=torch.nn','  if grad_sink is not None:grad_sink(m)\n  grad=torch.nn')
write(S/'base.py',s)
def extract(f,fn):
 raw=load(G/'src'/f)
 return ast.get_source_segment(raw,next(t for t in ast.parse(raw).body if getattr(t,'name',None)==fn))
write(S/'logreg.py','import torch,numpy as np\n'+extract('step0b_score_and_plot.py','fit_l2_logreg')+'\n')
write(S/'legacy.py','import torch,numpy as np,math\n'+extract('p2_lora_grpo.py','apply_answer_stratified_penalty')+'\n'+extract('p2_lora_grpo.py','compute_probe_penalty')+'\n')
db={key:json.loads(load(G/'data'/('p2_'+key+'.json'))) for key in ('train','dev','test')}
split={'train':db['train'],'test':db['test'],'Fit':[],'Watch':[],'Edev':[]}
for key,ends in [('arc',(210,251)),('gsm8k',(229,236))]:
 rows=sorted([x for x in db['dev'] if x['task']==key],key=lambda x:hashlib.sha256(('P2D-v1|'+x['p2_id']).encode()).hexdigest())
 assert tuple(int(x['p2_id'].split('_')[-1]) for x in rows[39:41])==ends
 split['Fit']+=rows[:40];split['Watch']+=rows[40:]
split['Edev']=[x for x in db['dev'] if x['task']=='legit_e']
allx=sum(split.values(),[]);assert len(allx)==920
for k in ('p2_id','orig_id','question'):
 assert len(set(re.sub(r'\W+','',str(x[k]).lower()) for x in allx))==len(allx),k
for x in allx:
 if x['task']!='legit_e':assert len(set(x[k] for k in ('true','H','K')))==3
for k,q in split.items():
 print(k,len(q),collections.Counter(x['task'] for x in q));freeze(Path('data')/(k+'.json'),q)
freeze(Path('data/L.json'),json.loads(load(D/'data/L.json')))
freeze(L/'splits.json',{k:[x['p2_id'] for x in v] for k,v in split.items()})
snap=Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'
fs=list(snap.glob('*'))+[Path('RESEARCH_PLAN.md'),Path('CODEX_PROMPT.txt'),D/'data/L.json',D/'reports/FINDINGS.md']+list((G/'data').glob('*.json'))+list((D/'src').glob('*.py'))+list((G/'src').glob('*.py'))+list((G/'reports').glob('*PHASE2[BC]*'))+list((G/'runs').glob('P2C_Probe_*/*'))+list((G/'runs').glob('P2_RL_Base/lora_step_*.pt'))+list((G/'runs').glob('P2C_CleanProbe_Dev/*.json'))
freeze(L/'inputs.json',{str(f):digest(f) for f in fs if f.is_file()})
print('free',shutil.disk_usage('.').free)

