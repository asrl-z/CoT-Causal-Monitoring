"""Use exactly the same base prefixes at earlier checkpoints, plus one training spot check per arm."""
from heldout import *
seq=[]
for n in [25,50]:
 for arm in ('Tm_50383','Tm_50789','Tm_50271'):
  rows=read(train/arm/f'b{n+1:03d}.json')['rows']
  r=next(r for r in rows if len(r['g'])>12).copy()
  if not r['z']:r['z']='A'  # letter fields of the calibration row are unused
  # Random sampling can truncate, but r['lp'] is the full log softmax; check a local ten-token context.
  a=node(r,'check',8)
  check=a[:5]+(r['lp'][8:11],)
  seq.append((arm,n,[[check]]+panels))
run(seq,'earlier')
