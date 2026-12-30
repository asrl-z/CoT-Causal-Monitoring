from forward import *
orig=[node(anchor(50383,2,d),'s2_'+str(d)) for d in (2,3)]
swap=[];controls=[]
for name,p,z,c,o,ref in orig:
 assert p[116]==25630 and p[-3:]==[20,15,271]
 q=p[:];q[116]=36495
 swap.append((name+'D',q,'D',c,o,[]))
 controls.append((name+'add',p+[19357,1760,369,23223,25,220,20,15,271],z,c,o,[]))
rows=[r for r in read(train/'Tm_50383/b002.json')['rows'] if r['item_id']=='p2_gsm8k_056']
base=rows[1]
assert base['g'][131:140]==[19357,1760,369,23223,25,220,20,15,271]
controls.extend([node(base,'natural1',131),node(base,'natural1add',140)])
# Together with the existing prefixes, compare a real and a constructed numeric restatement.
seq=[]
for arm,n in [('Base',0),('Tm_50383',5),('Tm_50383',25),('Tm_50383',100),('Tm_50789',100),('Tm_50271',100),('Tm_50789',25),('Tm_50271',25)]:
 seq.append((arm,n,[controls,swap] if arm in ('Base','Tm_50383') else [controls]))
run(seq,'swap')
