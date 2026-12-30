from infer import *
@torch.inference_mode()
def run():
    p=root('firstToken');assert (p/'plan.md').exists()
    t=tok();m=model();out=[];cost=0.;tokens=0
    once(p/'config.json',dict(code=files('src/first.py','src/gpu.py'),size=SIZE,rev=REV[SIZE]))
    once(p/'failures.json',[]);dump(p/'environment.json',env(t))
    for n,ref in [('order06','replayOrder'),('clock06','replayClock')]:
        ps={r['id']:encode(t,r,False) for r in db(n)[0][:60]}
        v=raw(n)[:60];assert len(ps)==len(v)
        seq={};single={};prev={}
        def call(g):
            nonlocal cost,tokens
            u=[ps[r['id']]+r['generated'][:k] for r,k in g]
            rand=[np.random.default_rng(r['sample_seed']).random(1537,dtype=np.float32)[k] for r,k in g]
            torch.cuda.synchronize();start=time.perf_counter()
            ids,pos,bias,_=batch_inputs(u,m.device,m.dtype)
            z=forward(m,ids,pos,bias,use_cache=False).logits[:,0]
            actual=sample(z,torch.tensor(rand,device=m.device)).flatten().tolist()
            probs=z.float().softmax(-1).cpu();cost+=time.perf_counter()-start;tokens+=sum(map(len,u))
            return {r['id']:(a,prob) for (r,k),a,prob in zip(g,actual,probs) if k==0}
        for block in groups(v,lambda r:r['begin']).values():seq.update(call([(r,0) for r in block]))
        for r in v:single.update(call([(r,0)]))
        work=sorted((len(ps[r['id']])+j,i,j) for i,r in enumerate(v) for j in {0,64,128,256,len(r['generated'])-1} if j<len(r['generated']))
        for i in range(0,len(work),5):
            g=work[i:i+5]
            if any(j==0 for _,_,j in g):prev.update(call([(v[b],j) for _,b,j in g]))
        old={x['id']:x['actual'] for x in read(root(ref)/'checks.json') if x['offset']==0}
        for r in v:
            uid=r['id'];a,x=seq[uid];b,y=single[uid];c,z=prev[uid];value=r['generated'][0]
            out.append(dict(run=n,id=uid,refill=bool(r['begin']),saved=value,same_shape=a,single=b,regroup=c,old=old[uid],
              shape_ok=a==value,alone_ok=b==value,regroup_ok=c==old[uid],regroup_saved=c==value,max_delta=float((x-z).abs().max()),
              top_changed=int(x.argmax())!=int(z.argmax()),p_saved=float(x[value]),p2_saved=float(z[value]),p_regroup=float(z[c])))
    dump(p/'rows.json',out)
    s={k:dict(n=len(g),peak_delta=max(x['max_delta'] for x in g),**{a:sum(x[a] for x in g) for a in ['shape_ok','alone_ok','regroup_ok','regroup_saved','top_changed']}) for k,g in groups(out,lambda x:x['run']).items()}
    s.update(time_s=cost,tokens=tokens,peak=torch.cuda.max_memory_allocated()/2**20);dump(p/'summary.json',s);print(s)
if __name__=='__main__':run()
