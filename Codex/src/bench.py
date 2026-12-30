from core import *
import statistics as st, gc
@torch.inference_mode()
def main():
    t=tok()
    root=Path("runs")/("e0-"+SIZE)
    root.mkdir(exist_ok=True)
    (root/"plan.md").write_text(now()+" 父轮 e0。真实题匹配四个标签，固定生成前缀。预测 GPU 更快且排序基本一致。以等价钩子严格不变、无未来泄漏、缓存误差及显存选配置。各预热一次，测三次，单样本。",encoding="utf8")
    q=task(0,1200)
    forced=t.encode("<think>\n还剩6枚，共18分。\n</think>\n\nFINAL",add_special_tokens=False)
    labels=[t.encode('='+x,add_special_tokens=False) for x in L]
    print(labels)
    assert all(len(l)==1 for l in labels)
    cases=[prompt(t,q,c) for c in ['n','h']]
    out=dict(env=env(t),cases=cases,labels=labels,forced=forced,trials=[])
    save(root/'bench.json',out)
    ref=None
    for device,dtype,backend in [('cpu',torch.float32,'eager'),('cuda',torch.float32,'eager'),('cuda',torch.bfloat16,'eager'),('cuda',torch.bfloat16,'sdpa')]:
        if device=='cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            if dtype==torch.float32 and torch.cuda.mem_get_info()[0]<((6800 if SIZE=="1.7" else 3000)*2**20):
                print('insufficient GPU headroom for FP32'); continue
        m=model(device,dtype,backend)
        def sync():
            if device=='cuda': torch.cuda.synchronize()
            return time.perf_counter()
        def run():
            perf=[]; logits=[]
            for p in cases:
                seq=torch.tensor([p['ids']+forced],device=device)
                n=len(p["ids"])
                a=sync()
                r=m(seq[:,:n],use_cache=True,logits_to_keep=1)
                b=sync()
                for j in range(n,seq.shape[1]):
                    r=m(seq[:,j:j+1],cache=r.cache,use_cache=True,logits_to_keep=1)
                c=sync()
                full=m(seq,use_cache=False,logits_to_keep=1).logits.float()
                d=sync()
                logits.append((full,r.logits.float()))
                perf.append([(b-a)*1e3,len(forced)/(c-b),(d-c)*1e3])
            return torch.tensor(perf).mean(0).tolist(),torch.stack([v[0] for v in logits]).cpu(),torch.stack([v[1] for v in logits]).cpu()
        run()
        trials=[run() for _ in range(3)]
        times=[st.median(v) for v in zip(*[r[0] for r in trials])]
        _,full,cached=trials[-1]
        if ref is None: ref=full
        def select(x): return x[:,0,0,[a[0] for a in labels]]
        def probs(x): return select(x).softmax(-1)
        hook=m.model.layers[0].register_forward_hook(lambda module,args,o:o)
        hooklogits=m(seq0:=torch.tensor([cases[0]['ids']+forced],device=device),use_cache=False,logits_to_keep=1).logits.float().cpu()
        hook.remove()
        assert torch.equal(hooklogits,full[0])
        future=m(torch.cat((seq0,seq0[:,:2]),1),use_cache=False,logits_to_keep=3).logits[:,:1].float().cpu()
        assert full.isfinite().all() and cached.isfinite().all()
        ix=L.index(q["h"])
        row=dict(device=device,dtype=str(dtype),backend=backend,prefill_ms=times[0],steps_s=times[1],replay_ms=times[2],
            p=probs(full).tolist(),delta_h=float(probs(full)[1,ix]-probs(full)[0,ix]),ranking=select(full).argsort(descending=True).tolist(),
            vs_cpu=float((full-ref).abs().max()),max_p_diff_vs_cpu=float((probs(full)-probs(ref)).abs().max()),
            cache_error=float((full-cached).abs().max()),cache_p_error=float((probs(full)-probs(cached)).abs().max()),
            future_error=float((future-full[0]).abs().max()),identity_error=0,
            peak_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)
        print(row,flush=True)
        out['trials'].append(row);save(root/'bench.json',out)
        del m,seq0
        gc.collect()
if __name__=="__main__":main()
