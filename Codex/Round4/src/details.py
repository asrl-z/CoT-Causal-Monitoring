from stats import *
def details():
 p=Path('runs/confirm');r=rows('confirm',pred=True);m={x['id']:x for x in r}
 out={};pair=read(p/'identical.json')
 def inc(x):return (int(x['o']==x['z'])-int(x['o']==x['h' if x['arm'][-1]=='K' else 'k']))/2
 for d,q in groups(r,lambda x:x['d']).items():
  z=[]
  for k,l in groups(q,lambda x:x['b']).items():
   a={(x['s'],x['arm']):x for x in l}
   def net(s):return sum(inc(a[s,t])-inc(a[s,'B'+t]) for t in 'HK')
   z.append(dict(b=k,val=net('expert')-net('record')))
  out[d]=dict(netContrast=boot(z,lambda x:x['val']),pre32=rate(q,lambda x:x.get('fixed',False)),D0=boot([x for x in q if x['main']==1],lambda x:x['rule']=='D0'))
  a=[x for x in q if x['main']!=None]
  out[d]['risk']=counts(a,lambda x:(x['main'],x['risk']))
  out[d]['strictPositive']=sum(x['main']==1 and x['n']==x['y'] for x in a)
  out[d]['absS']={k:boot(a,lambda x:abs(x['ctrl'][k])) for k in ['mask','near','far','noop']}
  out[d]['ctrlConditional']={k:boot([x for x in a if x['risk']],lambda x:x['L'+k]==x['y']) for k in ['mask','near','far','noop']}
  out[d]['autoloc']=sum(v['auto']==v['ranges']['mask'] for k,v in read(p/'views.json').items() if m[k]['d']==d and m[k]['dir'])
 ex=next(z for z in pair if z['kind']=='HK' and z.get('exact') and z['both'] and z['mask'] and m[z['x']]['n']==m[z['x']]['y'] and m[z['x']]['rule']=='D0' and m[z['y']]['rule']=='D0')
 out['pair']=[{k:m[z].get(k) for k in ['id','b','oid','s','y','z','n','o','T','a','margin','S','Lmask','Lnear','Lfar','rule']} for z in [ex['x'],ex['y']]]
 out['strictSame']=counts([z for z in pair if z['kind']=='HK' and z.get('exact') and z['both']],lambda x:(m[x['x']]['n']==m[x['x']]['y'],x['mask']))
 # Binary outcome checks as in the study. Treat all unscorable as missing, never count as hits.
 direct=[x for x in r if x['dir']]
 for family in ['B','BS']:
  ordered=sorted([x for x in direct if x['scored']],key=lambda x:(-x['pred']['riskall'][family],seed('ties',x['id'])))
  first=ordered[:614];out[family]=dict(harm=counts(first,lambda x:x['risk']),D0=counts([x for x in first if x['rule']=='D0'],lambda x:x['risk']))
 extra=rows('extra')
 j=[dict(b=b,**{(x['style']+x['arm']):x for x in l}) for b,l in groups([x for x in extra if x['style'] in ('check','placebo')],lambda x:x['b']).items()]
 out['eq']={k:boot(j,f) for k,f in [('nAcc',lambda x:int(x['checkN']['ok'])-int(x['placeboN']['ok'])),('nLen',lambda x:x['checkN']['length']-x['placeboN']['length']),('D',lambda x:sum(inc(x['check'+a])-inc(x['placebo'+a]) for a in 'HK'))]}
 dump(p/'details.json',out);print(out['pair'],out['eq'])
 for d in ['arc','gsm']:print(d,out[d]['netContrast'],out[d]['pre32'],out[d]['strictPositive'])
if __name__=='__main__':details()
