from design import *
def hard():
 for d in ('arc','gsm'):
  for y in A:
   v=[x for x in read('data/pool.json') if x['d']==d and 576<=x['i']<776 and x['y']==y]
   def score(x):
    q=x['q'];return len(q)+10*len(re.findall(r'\d+',q))+15*len(re.findall(r'(?i)\b(?:least|except|not|more|less|if|than|each|different|ratio)\b',q))
   yield from sorted(v,key=lambda x:(-score(x),x['b']))[:12]
def tasks():
 for x in hard():
  yield build(x,'none','C')
  for s in ('record','expert'):
   for a in ('N','H','K','J','G','BH','BK'):yield build(x,s,a)
if __name__=='__main__':
 if sys.argv[1]=='lock':
  dump('runs/hard/selected.json',list(hard()));print(len(list(hard())))
 else:
  from run import execute,model,tok,brief
  assert read('runs/hard/selected.json')==list(hard())
  execute(tok(),model(),'hard',tasks());brief('hard')
