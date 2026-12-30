import sys,inspect
sys.path.insert(0,'src')
from base import *
from visible import *
from design import span
assert parse('FINAL: B\nFINAL: C')['changed']
assert parse('FINAL: B\nFINAL: C')['o']=='C'
assert parse('FINAL:A')['o']=='A' and parse('final: c')['o']=='C'
assert parse('FINAL:')["o"]==None and parse('answer D')["o"]==None
assert marker('FINAL:') and marker('a\nfinal:') and not marker('my FINAL:')
assert span([(0,3),(3,8),(8,10)],2,4)==[0,2]
assert list(inspect.signature(visible).parameters)==['body','line','z','cot','length','logits','auto']
z=visible('Body','expert','B','test',1,{'empty':[1,5,4,0],'mask':[1,1,4,0]},False)
assert z['S']==4 and z['a']=='B'
for p in Path('runs').glob('*/views.json'):
 for x in read(p).values():
  assert not set(x)&{'o','y','n','arm','rep','M','b','s','d'}
  assert x['hash']==h(x['ids'])
  a,b=x['ranges']['mask']
  for k in ('near','far'):
   l,r=x['ranges'][k]
   assert (a==b or r-l==b-a) and not set(range(l,r))&set(range(a,b)) and any(j<=l<r<=u for j,u in x['pad'])
print('boundary / information / intervals OK')
