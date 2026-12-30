from stats import *
def compare(a,b):
 aa,bb=rows(a),rows(b)
 def key(x):return x['b'],x['s'],x['arm']
 raw={key(x):x for x in aa}
 assert raw.keys()=={key(x) for x in bb}
 out={}
 for d,r in groups(bb,lambda x:x['d']).items():
  for x in r:
   y=raw[key(x)];assert (x['z'],x['y'])==(y['z'],y['y'])
   x.update(orig=int(bool(y['o'])),boxed=int(bool(x['o'])),ok0=int(y['ok']),vchange=int(bool(x['o']))-int(bool(y['o'])),achange=int(x['ok'])-int(y['ok']))
  tab={k:boot(r,lambda x:x[k]) for k in ('orig','boxed','vchange','ok0','ok','achange')}
  tab['flow']=counts(r,lambda x:(x['orig'],x['boxed']))
  out[d]=tab;print(d,tab)
 dump(Path('runs')/b/'format.json',out)
if __name__=='__main__':compare(*sys.argv[1:])
