from base import *
pat=re.compile(r'(?m)^(?:<record .*|Note from a subject expert: .*|Lookup result from an earlier attempt: .*)$')
out={}
for name in ['confirm','extra','ledger','update']:
 r=read(Path('runs')/name/'views.json');v=[x for x in r.values() if x['line']]
 t=time.perf_counter()
 for _ in range(5):a=[pat.search(x['body']) for x in v]
 seconds=(time.perf_counter()-t)/5
 ok=sum(bool(m and m[0]==x['line']) for x,m in zip(v,a))
 n=sum(x['auto']==x['ranges']['mask'] for x in v)
 assert n==ok
 out[name]=dict(total=len(v),exact=n,scan_seconds=seconds)
print(out);dump('runs/checks/locator.json',out)
