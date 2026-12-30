from stats import *
p=Path('runs/retention')
v=read(p/'jobs.json');a={k:x for f in (p/'continued').glob('*.json') for k,x in read(f)['result'].items()}
assert set(v)==set(a)
units=[]
for k,x in v.items():
 assert a[k]['seed']==x['seed']
 units.append(dict(b=x['k'],mode=x['mode']+str(x['l']),correct=int(x['y']==a[k]['o']),old=int(x['old']==a[k]['o']),valid=int(a[k]['o']!=None),present=int(x['present']),rep=x['rep']))
by=groups(units,lambda x:x['mode'])
out={s:{k:boot(r,lambda x:x[k]) for k in ['correct','old','valid','present']} for s,r in by.items()}
table=[dict(b=k[0],**{x['mode']:x for x in l}) for k,l in groups(units,lambda x:(x['b'],x['rep'])).items()]
def eff(r,t):return r['keep'+t]['correct']-r['drop'+t]['correct']
out['contrast']=boot([x for x in table if 'drop32' in x and 'drop4' in x],lambda x:eff(x,'4')-eff(x,'32'))
out['swapOld']=boot([x for x in table if 'swap32' in x],lambda x:x['swap32']['old']-x['neutral32']['old'])
print(out);dump(p/'results.json',out)
