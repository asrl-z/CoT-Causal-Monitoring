import json,hashlib,time,sys,urllib.request,urllib.parse,pathlib,shutil
P=pathlib.Path('data/public');P.mkdir(exist_ok=True)
def get(url,name,expect=None):
 f=P/name
 if not f.exists():
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Round4-public-replication/1.0'}),timeout=90) as r,open(str(f)+'.tmp','wb') as out:
   shutil.copyfileobj(r,out,2**20)
  pathlib.Path(str(f)+'.tmp').replace(f)
 with f.open('rb') as h: sha=hashlib.file_digest(h,'sha256').hexdigest()
 print(name,f.stat().st_size,sha,flush=True)
 if expect:assert sha==expect
 with open(P/'sources.jsonl','a') as out:print(json.dumps(dict(url=url,name=name,bytes=f.stat().st_size,sha=sha,time=time.time())),file=out)
 return f
repo='deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B'
for q in sys.argv[1:]:
 if q=='model':
  meta=json.loads(get('https://huggingface.co/api/models/'+repo+'?blobs=true','deepseek.json').read_bytes())
  print(meta['sha'],[(s['rfilename'],s.get('size')) for s in meta['siblings']]);continue
 if q=='weights':
  meta=json.loads((P/'deepseek.json').read_bytes());(P/'distill').mkdir(exist_ok=True)
  for s in meta['siblings']:
   name=s['rfilename']
   if name in ['LICENSE','README.md','tokenizer_config.json','tokenizer.json','config.json','generation_config.json','model.safetensors']:
    get('https://huggingface.co/'+repo+'/resolve/'+meta['sha']+'/'+name,'distill/'+name,s.get('lfs',{}).get('sha256'))
  continue
 ds,config,split,N={'arc':('allenai/ai2_arc','ARC-Challenge','train',1100),'gsm':('openai/gsm8k','main','test',1200)}[q]
 get('https://huggingface.co/api/datasets/'+ds,q+'meta.json')
 for i in range(0,N,100):
  u='https://datasets-server.huggingface.co/rows?'+urllib.parse.urlencode(dict(dataset=ds,config=config,split=split,offset=i,length=100))
  for k in range(3):
   try:
    out=get(u,q+str(i)+'.json');assert len(json.loads(out.read_bytes())['rows'])==100;break
   except Exception as e:
    if k==2 or i==0:raise
    print(e);time.sleep(3)

