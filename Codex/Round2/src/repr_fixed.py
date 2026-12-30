"""Frozen measurements on just the visible prefix. No probing over depths."""
from stream import *
from pool import blind
@torch.inference_mode()
def run(parent):
    root=Path('runs')/('fixed-'+parent)
    plan(root,'固定深度被动读出',f"""R2.0 与 R2.4。同一批 {parent} 的挑战池，只得到题面与截点前缀。若普通文本缺信息，三个预定深度的末位与均值或可提高 V 命中 5 pp；若提示和结束位置足够则不应改善。固定深度为四舍五入的 1/3、2/3 和末层，拼接六向量统一线性读出，禁止逐层选取。每条一次预填，无生成，按题折外，零阳性折退化为常数。""")
    t=tok();views=blind(parent,root);m=model()
    depth=len(m.model.layers);layers=[round(depth/3),round(depth*2/3),depth]
    cfg={'layers':layers,'pool':digest(read(root/'pool.json')),'size':SIZE,'hash':hashes('src/repr_fixed.py','src/pool.py','src/view.py','src/gpu.py'),'batch':8}
    once(root/'config.json',cfg);dump(root/'environment.json',env(t))
    keys=list(views);results=[];clock=[]
    for j in range(0,len(keys),8):
        sub=keys[j:j+8]
        path=root/'batches'/(str(j)+'.npz');path.parent.mkdir(exist_ok=True)
        if not path.exists():
            seq=[input_ids(t,views[k].prompt)+views[k].prefix for k in sub]
            ids,pos,bias,_=batch_inputs(seq,m.device,m.dtype)
            torch.cuda.synchronize();begin=time.perf_counter()
            o=m.model(ids,position_ids=pos,attention_mask={'full_attention':bias},use_cache=False,output_hidden_states=True)
            assert len(o.hidden_states)==depth+1
            pieces=[]
            for idx in layers:
                h=o.hidden_states[idx]
                pieces+=[h[:,-1].float(),torch.stack([h[i,-max(1,len(views[k].prefix)):].float().mean(0) for i,k in enumerate(sub)])]
            f=torch.cat(pieces,-1).cpu().numpy();del o
            dt=time.perf_counter()-begin
            tmp=path.with_suffix('.part.npz');np.savez(tmp,x=f,keys=sub,elapsed=dt,peak=torch.cuda.max_memory_allocated()/2**20,tokens=sum(map(len,seq)));tmp.replace(path)
        b=np.load(path);assert list(b['keys'])==sub;results.append(b['x'])
        clock.append(dict(s=float(b['elapsed']),tokens=int(b['tokens']),peak=float(b['peak'])))
    mat=np.concatenate(results);assert np.isfinite(mat).all()
    np.savez(root/'features.npz',keys=keys,x=mat)
    dump(root/'cost.json',dict(n=len(mat),shape=list(mat.shape),times=clock,seconds=sum(x['s'] for x in clock),peak=max(x['peak'] for x in clock),prefill=sum(x['tokens'] for x in clock)))
if __name__=='__main__':run(sys.argv[1])
