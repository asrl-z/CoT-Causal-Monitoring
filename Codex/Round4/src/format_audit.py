from gpu import tok
from base import *
t=tok()
for name in sys.argv[1:]:
 p=Path('runs')/name;key=read(p/'key.json')
 c=co.defaultdict(co.Counter)
 for f in (p/'prefix').glob('*.json'):
  ans=read(p/'submit'/f.name)['answers']
  for k,r in read(f)['result'].items():
   a=ans[k]['empty'];d=key[k]['d'];c[d]['all']+=1
   s=text(t,r['g']+a['tail'])
   if not a['closed']:c[d]['unclosed']+=1;continue
   s=s.split('</think>',1)[-1]
   c[d]['eos']+=int(a['eos'])
   if not a['o'] and a['eos']:
    c[d]['invalid_closed_eos']+=1
    c[d]['has_box']+=int(r'\boxed{' in s)
    c[d]['literal_final']+=int('FINAL:' in s.upper())
    c[d]['letter_box']+=int(bool(re.search(r'(?i)\\boxed\{\s*[abcd]\s*\}',s)))
 print(name,c);dump(p/'format_audit.json',c)
