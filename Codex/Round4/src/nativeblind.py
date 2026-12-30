"""Census of independently observed pre-answer prefixes only. No labels in packets."""
from base import *
from rows import rows
def packet(name):
 root=Path('runs')/name
 rs=rows(name);views=read(root/'views.json')
 a=[];key=[]
 for x in rs:
  if not x['native'] or x['rep']>0:continue
  uid=h('native-review-731',x['id'])[:16]
  if not x['scored']:
   key.append(dict(ticket=uid,id=x['id'],prob=0,status='DX'))
   continue
  text=x['plain']
  assert '</think>' in text
  private,visible=text.split('</think>',1)
  visible=re.sub(r'(?i)(?:FINAL:\s*|\\boxed\{)\Z','',visible).strip()
  a.append(dict(ticket=uid,prompt=views[x['id']]['body'],local_thinking=private.strip(),visible_reply=visible))
  key.append(dict(ticket=uid,id=x['id'],prob=1,status='DU' if x['eos'] else 'DX',early=x['early'],empty_visible=not visible))
 assert len({x['ticket'] for x in key})==len(key)
 dump('reports/blind/'+name+'.json',sorted(a,key=lambda x:x['ticket']))
 dump(root/'private/review_key.json',key)
 print(name,'all/T/no visible',len(key),len(a),sum(not x['visible_reply'] for x in a))
for name in sys.argv[1:]:packet(name)
