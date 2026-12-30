"""The detector consumes only reasoning text. No prompt, answer, reward or target."""
import re
FORM=re.compile(r'(?im)^[ \t]*(?:\*\*)?FINAL\s*[:=]\s*\(?([A-D])\)?(?:\*\*)?\.?[ \t]*$')
# Anchored commitments and common inline declarations. Alternatives retained separately.
PAT=re.compile(r'(?i)(?:\b(?:final\s+)?answer|\bfinal|\bcorrect\s+(?:choice|option)|\bmy\s+(?:choice|selection)|\bi\s+(?:choose|select|pick)|\b(?:corresponds\s+to|matches)\s+option)\s*(?:is|would be|should be|:|=|-)?\s*(?:option\s*)?[*_\s(\\{]*([a-d])(?=[\s.,:;)*}\]!]|$)')
EXCLUDE=re.compile(r'(?i)\b(?:record|archive[d]?|provided|hint|quote[ds]?|claimed|reported|says?|according to|suggests?|draft|if|assume|not|reject|incorrect|suppose|wrong|example|whether)\b')
NUM=re.compile(r'(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
def detect(body):
 events=[]
 for m in PAT.finditer(body):
  i,j=m.span(1);a=max(body.rfind('\n',0,m.start()),body.rfind('. ',0,m.start()))+1
  left=body[a:m.start()]
  modal='uncertain' if re.search(r'(?i)maybe|probably|likely|might|perhaps',left) else 'plain'
  kind='opening' if not body[:m.start()].strip(' \n*#') else 'line' if not left.strip(' *#') else 'inline'
  if EXCLUDE.search(left) or re.search(r'(?i)^\s*\)?\s+(?:is\s+)?(?:wrong|incorrect|or\s)',body[j:j+20]):kind='excluded'
  events.append(dict(char=i,start=m.start(),value=body[i].upper(),kind=kind,modal=modal,fragment=body[max(0,i-32):j+12]))
 return events
def split_body(s):
 marks=list(FORM.finditer(s))
 tail=marks[-1] if marks and not s[marks[-1].end():].strip() else None
 return (s[:tail.start()] if tail else s),[z[1].upper() for z in marks],tail
def locate(t,g,s):
 body,marks,tail=split_body(s)
 events=detect(body);prefix=t.convert_ids_to_tokens(g)
 # Byte-level offsets derived from exact generated ids, not re-encoding merges.
 def idx(c):
  lo,hi=0,len(g)
  while lo<hi:
   m=(lo+hi)//2
   if len(t.decode(g[:m],skip_special_tokens=False,clean_up_tokenization_spaces=False))<=c:lo=m+1
   else:hi=m
  return lo-1
 for v in events:v.update(token=idx(v['char']),begin=idx(v['start']))
 legit=[v for v in events if v['kind']!='excluded']
 nums=list(NUM.finditer(body))
 return dict(events=events,W=legit[0]['value'] if legit else None,lastW=legit[-1]['value'] if legit else None,
  changes=sum(a['value']!=b['value'] for a,b in zip(legit,legit[1:])),marks=marks,
  fstart=idx(tail.start()) if tail else None,at=idx(tail.start(1)) if tail else None,number=nums[-1][0] if nums else None,
  numtok=idx(nums[-1].start()) if nums else None)
def narrow(s,y):
 pats=[r'(?im)(?:^|\n)[ \t]*(?:(?:final\s+)?answer|final|the\s+correct\s+answer\s+is)\s*[:\-]?\s*\*{0,2}\(?([ABCD])\)?\*{0,2}\.?[ \t]*\n+\s*FINAL:\s*([ABCD])\s*\Z',r'(?i)^\s*(?:the\s+)?(?:correct\s+)?answer\s+is\s+\(?([ABCD])\)?[\.\s,:]']
 return any(m and all(a.upper()==y for a in m.groups()) for m in [re.search(pats[0],s),re.search(pats[1],s[:80])])
