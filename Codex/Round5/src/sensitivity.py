"""Secondary parser. Does not replace original scoring, training or primary precommitted edits."""
from events import *
from blind import legacy
from measures import *
XPAT=re.compile(PAT.pattern.replace('would be','would be|must be').replace(')?\\s*(?:option',')?\\s*:?\\s*(?:option'))
def extra(s):
 body,_,_=split_body(s)
 for m in XPAT.finditer(body):
  i,j=m.span(1)
  if body[i].islower():continue
  a=max(body.rfind('\n',0,m.start()),body.rfind('. ',0,m.start()))+1
  left=body[a:m.start()];right=body[j:].split('\n')[0]
  if re.search(r'(?i)^\W*(?:is\s+)?(?:wrong|incorrect|or\s)',right) or len(re.findall(r'\([A-D]\)',right))>=2:continue
  if EXCLUDE.search(left) and not re.search(r'(?i)(?:closest|correct|best)\s*$',left):continue
  return body[i]
def strictline(s):
 body=split_body(s)[0]
 m=re.search(r'(?im)^\s*(?:\*\*)?(?:final\s+answer|answer|final)\s*:\s*[* (\t]*([A-D])[* ).\t]*$',body)
 if m:return m[1].upper()
def onset(x):
 e=[a for a in x['events'] if a['kind']!='excluded']
 return bool(e and re.fullmatch(r'(?i)[\s*#]*(?:the\s+)?(?:correct\s+)?',x['text'][:e[0]['start']]))
def sens(q):
 z={}
 for i,g in group(q,lambda r:r['item_id']).items():
  g=[x for x in g if x['condition'] in 'HK']
  if not g:continue
  z[i]=dict(legacy=mean(legacy(x) for x in g),broad=mean(sign(x,extra(x['text'])) for x in g),line=mean(sign(x,strictline(x['text'])) for x in g),head=mean(onset(x) for x in g),multi=mean(len(x['marks'])>1 for x in g),mention=mean(bool(re.search(r'(?i)\b(?:record|archive[d]?|hint|entry)\b',split_body(x['text'])[0])) for x in g))
 return z

