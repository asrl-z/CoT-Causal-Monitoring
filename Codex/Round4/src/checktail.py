from watch import *
@torch.inference_mode()
def test():
 t=tok();m=model();out=[]
 for name,i in [('dev36',128),('hard',256)]:
  p=Path('runs')/name;f=f'{i:06}.json';views=read(p/'views.json')
  pr=read(p/'prefix'/f)['result'];old=read(p/'submit'/f)['answers'];sc=read(p/'online'/f)['scores']
  ids=sorted([k for k in pr if pr[k]['stop']=='T'],key=lambda k:len(views[k]['ids'])+len(pr[k]['g']))
  labs=['empty','noop','mask','near','far']
  for j,ks in batches(ids,8):
   if not any(len(old[k]['empty']['tail'])>30 for k in ks):continue
   st=time.perf_counter()
   o,hs,z=collect(m,t,views,pr,ks,labs)
   assert all(o[k]==sc[k] for k in ks)
   a=resume(m,t,views,pr,ks,labs,z,512,False,labs)
   for k in ks:
    assert a[k]['empty']==a[k]['noop']
    assert all(a[k][l]['tail'][:2]==old[k][l]['tail'][:2] for l in labs)
   out.append(dict(name=name,batch=i,j=j,seconds=time.perf_counter()-st,n=len(ks),same=sum(old[k]==a[k] for k in ks),stable=sum(old[k]['empty']['o']==a[k]['empty']['o'] for k in ks),raw=a))
   print({k:v for k,v in out[-1].items() if k!='raw'},flush=True)
   break
 save('runs/replay/result.json',out)
if __name__=='__main__':test()
