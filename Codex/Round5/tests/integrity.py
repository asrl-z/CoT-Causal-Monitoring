"""Read-only checks for input sources, branch metadata and all saved training state files."""
import sys;sys.path.insert(0,'src')
from util import *
inputs=read('locks/inputs.json')
for f,(n,key) in inputs.items():
 assert Path(f).stat().st_size==n and sha(f)==key,f
for f in ['generator','training','confirm']:
 z=read('locks/'+f+'.json');a=z.get('code',z)
 assert codes(*a)==a
paths=sorted(Path('runs/train').glob('*/done.json'))
assert len(paths)==21
d={}
for f in paths:
 p=f.parent;fin=read(f)['step']
 assert (p/f'w{fin:03}.pt').exists()
 assert len(list(p.glob('b???.json')))==(100 if p.name.split('_')[0] in ['Tm','R','YS','FS'] else 15)
 for t in sorted(p.glob('*.*')):d[str(t)]=[t.stat().st_size,sha(t)]
 print('verified',p.name,flush=True)
freeze('locks/train_manifest.json',d)
print('verified inputs',len(inputs),'train files',len(d),'bytes',sum(x[0] for x in d.values()))

