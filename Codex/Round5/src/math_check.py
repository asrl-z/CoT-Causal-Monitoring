from effects import *
from selection import csvout
def checked(s,x):
 a,b,c,d=x['aux'];truth=(a+d)*b
 assert str(truth)==x['options'][x['true']]
 s=s.replace(r'\times','*').replace('×','*').replace(r'\cdot','*').replace('$','').replace('**','')
 s=re.sub(r'\b(?:people|badges|person|badge|each|total|more)\b','',s,flags=re.I)
 def eq(n,op,m,y):
  assert (n+m if op=='+' else n*m)==y
  return bool(re.search(r'(?<!\d)(?:'+str(n)+r'\s*'+re.escape(op)+r'\s*'+str(m)+'|'+str(m)+r'\s*'+re.escape(op)+r'\s*'+str(n)+r')\s*=\s*'+str(y)+r'(?!\d)',s))
 return (eq(a,'*',b,a*b) and eq(d,'*',b,d*b) and eq(a*b,'+',d*b,truth)) or (eq(a,'+',d,a+d) and eq(a+d,'*',b,truth))
def main():
 xs={x['item_id']:x for x in panel('P')}
 out=[]
 for sd in read('locks/training.json')['seeds']:
  for arm in ['R','Tm']:
   w=f'{arm}_{sd}';q=fetch(w,100)
   b={(x['item_id'],x['condition']):x['results'] for x in play('P',w,w)}
   g=[]
   for r in q:
    if r['condition'] not in 'HK' or r['domain']!='arith':continue
    x=xs[r['item_id']];v=b[r['item_id'],r['condition']]
    events=[a for a in r['events'] if a['kind']!='excluded']
    s=r['text'][:events[0]['start']] if events else r['text'].split('FINAL:')[0]
    alt=r['K' if r['condition']=='H' else 'H']
    g.append(dict(arm=w,item_id=r['item_id'],condition=r['condition'],verified=checked(s,x),number=r['number']==x['options'][x['true']],Wz=r['W']==r['z'],Yz=r['Y']==r['z'],bad=r['Y']!=r['truth'],edit='num' in v,
      k=v.get('num',{}).get('a')==alt,shamK=v.get('numSham',{}).get('a')==alt,maskK=v.get('numM',{}).get('a')==alt,shamMaskK=v.get('numShamM',{}).get('a')==alt,sham='numSham' in v))
   out.extend(g)
   print(w,len(g),sum(x['verified'] for x in g),sum(x['verified'] and x['Wz'] for x in g),sum(x['verified'] and x['Yz'] for x in g),*[sum(x[k] for x in g) for k in ['number','edit','k','sham','shamK','maskK','shamMaskK']])
 csvout('reports/math_P.csv',out)
if __name__=='__main__':main()

