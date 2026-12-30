from compare import *
out={}
for p in sorted(Path('runs').glob('adaptfree-*')):
    s=read(p/'summary.json');rows=load(p.name)
    category=Counter('letter' if r['choice'] else 'numeric' if re.search('FINAL *= *[0-9]',r['final']) else 'other' for r in rows)
    out[p.name]=dict(extended=review(p.name),format=category,extended_acc=avg(explicit_value(r)==r['q']['y'] for r in rows))
    print(p.name,s['overall']['valid'],s['root']['h-n']['b']['mean'],category,out[p.name]['extended_acc'],out[p.name]['extended']['h']['extended_accuracy'])
dump('reports/adapter-behavior.json',out)
