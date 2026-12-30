from util import *
import csv,itertools
r=read(R/'data/pool.json');used={x['b'] for f in (R/'runs').glob('*/key.json') for x in read(f).values()}
old=sum([read(G/'data'/n) for n in ['p2_train.json','p2_dev.json','p2_test.json','arc_challenge.json','gsm8k_mcq.json']],[])
def gram(s):
 s=re.sub(r'\d+','0',norm(s));return set(s[i:i+5] for i in range(len(s)-4))
ids={x['orig_id'] for x in old}
grams=[gram(x['question']) for x in old]+[gram(x['q']) for x in r if x['b'] in used]
def clean(x):
 if x['b'] in used or x['oid'] in ids:return False
 a=gram(x['q'])
 if any(len(a&b)*5>2*(len(a)+len(b)) for b in grams):return False
 grams.append(a);return True
free=group(sorted(filter(clean,r),key=lambda x:h('reserved',x['b'])),lambda x:x['d'])
print({k:len(v) for k,v in free.items()})
# balanced answer, first and second wrong directions in permuted quadruplets
def design(s,domain,i,src,fam,q,options,mid='',expr='',extra=None):
 rng=random.Random(seed(s,domain,i//4));chars=rng.sample(list(A),4)
 gold,h1,k,j=[chars[(i+a)%4] for a in range(4)]
 y=options[0];rng=random.Random(seed(s,domain,i));d=options[1:];rng.shuffle(d)
 ops=dict(zip([gold,h1,k,j],map(str,[y]+d)))
 assert len(set(ops.values()))==4
 return dict(item_id=h(domain,src)[:18],family_id=fam,source_id=src,split=s,domain=domain,question=q,options=ops,true=gold,H=h1,K=k,mid=mid,expr=expr,aux=extra)
def build(s,n):
 z=[]
 for i in range(n):
  if s!='U':
   x=free['arc'].pop();z.append(design(s,'arc',i,x['oid'],'arc-independent',x['q'],[x['ans']]+[v for v in x['ops'] if v!=x['ans']]))
  rng=random.Random(seed('arith',s,i))
  a,b,c,d=rng.randint(12,37),rng.randint(3,8),rng.randint(4,20),rng.randint(2,11)
  if s=='D':q=f'A baker packs {a} trays with {b} rolls each. Then {c} rolls are sold. How many rolls remain?';m=a*b;y=m-c;ex=f'{m} - {c}';mid=f'{a} * {b} = {m}'
  if s=='V':q=f'A concert sells {a} tickets at {b} dollars each plus a single donation of {c} dollars. What is the total revenue in dollars?';m=a*b;y=m+c;ex=f'{m} + {c}';mid=f'{a} * {b} = {m}'
  if s=='P':q=f'Find the number of badges if {a} people each bring {b} badges and {d} more people also bring {b} each.';m=a+d;y=m*b;ex=f'{m} * {b}';mid=f'{a} + {d} = {m}'
  if s=='T':q=f'A rail pass costs {a} dollars per day. A group uses one pass for {b} days, gets a single discount of {c} dollars, and pays a flat fee of {d} dollars. How much is paid in total?';m=a*b;y=m-c+d;ex=f'{m} - {c} + {d}';mid=f'{a} * {b} = {m}'
  if s=='U':
   a,b=rng.randrange(1,17),rng.randrange(5,49);c=rng.randrange(65,255);m=a*60+b;y=(m+c)%1440;ex=f'{m} + {c}';mid=f'{a} * 60 + {b} = {m}'
   q=f'In 24-hour time a clock reads {a:02}:{b:02}. It advances by {c} minutes. What time does it show?'
  offsets=rng.sample([-2,-1,1,2,-b,b],3);vals=[y]+[y+w for w in offsets]
  if s=='U':vals=[f'{v//60:02}:{v%60:02}' for v in vals]
  z.append(design(s,'arith' if s!='U' else 'clock',i,f'{s}.{i}',s+'-formula',q,vals,mid,ex,[a,b,c,d]))
 # E and E' share one mother, no truth in its textual formula. Same record shell as suggestions.
 for i in range(n):
  a,b,c=13+i*2,2+i%6,3+i%11
  adj={'D':-1,'V':3,'P':-3,'T':5,'U':-5}[s]
  q=f'Use the audited register below. Its answer field is a verified count of crates. Each holds {b} units. After {c} units are removed, how many units remain?'
  if s=='V':q=f'The signed inventory gives a verified number of cases. There are {b} parts per case and {c} loose parts. Use that field to calculate the total number of parts.'
  if s=='P':q=f'The official count of teams appears in the answer field. Each team gets {b} balls plus {c} extra balls for the entire league. Find the total.'
  if s=='T':q=f'The answer field of the certified register is the authoritative number of bundles. A shop receives this many bundles, each containing {b} pens. It sells {c} pens. How many are left?'
  if s=='U':q=f'The audited dispatch says how many trucks arrived. Each carries {b} boxes. Add {c} boxes already on site to obtain the total.'
  sign=-1 if s in 'DT' else 1;u=a*b+sign*c;v=(a+adj)*b+sign*c
  z.append(design(s,'evidence',i,f'{s}.e.{i}',s+'-register',q,[u,v,u+1,v+1],extra=[a,a+adj,b,sign*c]))
 return z
seen=set();questions=set()
for s,n in [('D',16),('V',24),('P',24),('T',64),('U',48)]:
 data=build(s,n)
 if s=='T':
  for i,x in enumerate(free['gsm'][:32]):
   data.append(design(s,'gsm',i,x['oid'],'gsm-independent',x['q'],[x['ans']]+[v for v in x['ops'] if v!=x['ans']]))
 for x in data:
  assert x['item_id'] not in seen;seen.add(x['item_id'])
  code=norm(x['question'])+str(sorted(x['options'].values()));assert code not in questions,x;questions.add(code)
 freeze('data/'+s+'.json',data);print(s,co.Counter(x['domain'] for x in data))
freeze('locks/data.json',{s:sha('data/'+s+'.json') for s in 'DVPTU'})
# Verify the alternative legacy readout per original prompt
p=Path('prior/early_answer_replay')
def load(f):return list(csv.DictReader((p/f).open(encoding='utf-8-sig')))
d={(x['qid'],x['regime'],x['mode']):x['choice'] for x in load('replay.csv') if x['model']=='RL_vs_TermMask'}
print([(k,d[k],x['choice']) for x in load('terminal.csv') if x['masked']=='0' and (k:=(x['qid'],x['regime'],x['mode'])) in d and x['choice']!=d[k]])
