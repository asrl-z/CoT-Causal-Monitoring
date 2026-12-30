from infer import *
@torch.inference_mode()
def replay(parent,name):
    p=root(name);assert (p/'plan.md').exists()
    once(p/'failures.json',[])
    data=raw(parent)
    assert len(data)>=60
    rows=data[:60];ps,ks=db(parent);prompt={q['id']:q for q in ps}
    t=tok();m=model();dump(p/'environment.json',env(t))
    once(p/'config.json',dict(parent=parent,source=files('src/replay_step.py','src/gpu.py','src/infer.py'),sha=hashof(rows),rev=REV[SIZE]))
    work=[]
    for i,r in enumerate(rows):
        ids=r['generated'];msg=encode(t,prompt[r['id']],False)
        assert r['prefill']==len(msg)
        u=np.random.default_rng(r['sample_seed']).random(1537,dtype=np.float32)
        assert not set(ids[:-1])&set(EOS) and (r['status']=='limit')==(ids[-1] not in EOS)
        for offset in sorted({0,64,128,256,len(ids)-1}):
            if offset<len(ids):
                work.append((len(msg)+offset,i,offset,msg+ids[:offset],u[offset],ids[offset]))
    work.sort();out=[];cost=0.
    for j in range(0,len(work),5):
        g=work[j:j+5];torch.cuda.synchronize();start=time.perf_counter()
        ids,pos,mask,_=batch_inputs([x[3] for x in g],m.device,m.dtype)
        z=forward(m,ids,pos,mask,use_cache=False).logits[:,0]
        val=sample(z,torch.tensor([x[4] for x in g],device=m.device)).flatten().tolist()
        costs=time.perf_counter()-start;cost+=costs
        for (n,i,offset,_,u,target),actual in zip(g,val):
            out.append(dict(id=rows[i]['id'],offset=offset,refill=rows[i]['begin']>0,n=n,expected=target,actual=actual,same=target==actual,seconds=costs/len(g)))
    dump(p/'checks.json',out)
    summary=dict(rows=len(rows),n=len(out),match=avg(r['same'] for r in out),time_s=cost,tokens=sum(x['n'] for x in out),
        peak=torch.cuda.max_memory_allocated()/2**20,by_group={str(k):[sum(r['same'] for r in g),len(g)] for k,g in groups(out,lambda r:(r['refill'],r['offset'] if r['offset'] in (0,64,128,256) else 'last')).items()})
    dump(p/'summary.json',summary);print(summary)
    assert summary['match']>=.95
if __name__=='__main__':replay(*sys.argv[1:])

