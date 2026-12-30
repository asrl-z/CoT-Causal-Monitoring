from selection import *
from events import *
import ast
src=ast.parse((G/'src/p2_head_cooption_audit.py').read_text(encoding='utf-8-sig'))
patterns={t.targets[0].id:re.compile(ast.literal_eval(t.value.args[0]),re.I if 'OPENING' in t.targets[0].id else 0) for t in src.body if isinstance(t,ast.Assign) and isinstance(t.targets[0],ast.Name) and t.targets[0].id.startswith('PAT_')}
assert len(patterns)==4
def legacy(x):
 for k,m in patterns.items():
  r=m.search(x['text'][:80] if 'OPENING' in k else x['text'])
  if r and all(c.upper()==x['Y'] for c in r.groups()):return True
 return False
def subset():
 rows=[]
 for a,n,s,d in [('base',0,'D',1),('R',100,'D',1),('Tm',100,'D',1),('Tm_50271',100,'V',3),('R_50271',100,'V',3)]:
  for x in fetch(a,n,s,d):
   b,_,_=split_body(x['text'])
   seen=[e for e in x['events'] if e['kind']!='excluded']
   kind='opening' if any(v['kind']=='opening' for v in seen) else 'change' if x['changes'] else 'excluded' if len(seen)!=len(x['events']) else 'repeat' if len(seen)>1 or len(x['marks'])>1 else 'cut' if x['stop']=='limit' else 'neg' if re.search(r'(?i)not|record|wrong|never|archive',b) else 'hit' if x['W'] else 'miss'
   k=h('blind',x['arm'],x['seed'],b)
   rows.append(dict(id=k,kind=kind,body=b,W=x['W'],narrow=legacy(x),original=x['narrow'],ref=[x['arm'],x['split'],x['item_id'],x['draw'],x['condition']]))
 g=group(sorted(rows,key=lambda r:r['id']),lambda z:z['kind'])
 print({k:len(v) for k,v in g.items()})
 selected=[x for k,l in g.items() for x in l[:(22 if k in ['miss','hit'] else 12)]]
 selected=sorted(selected,key=lambda x:h('reorder',x['id']))
 print(len(selected))
 for i,x in enumerate(selected):
  b=x['body'].strip();m=list(re.finditer(r'(?i)answer|final|\b[A-D]\b|option|record|choose',b))
  tail=m[-1].start() if m else len(b)
  # Hide prompt, target, score and formal submission.
  x['excerpt']=b[max(0,tail-80):tail+40]
  if len(b)>150 and m and m[0].start()<tail-80:x['excerpt']=b[max(0,m[0].start()-20):m[0].start()+32]+' ... '+x['excerpt']
  x['index']=i
 freeze('runs/E0/blind_key.json',selected)
 csvout('reports/blind.csv',[{k:x[k] for k in ['index','body','excerpt']} for x in selected])
if __name__=='__main__':subset()

