"""Patch the contextualized K/V at the same token from an alternative prompt with the same tag."""
from access import *
from analyze import avg
@torch.inference_mode()
def run(t,m):
    root=Path('runs')/('kvsplit-'+SIZE);root.mkdir(exist_ok=True)
    parent='match-'+SIZE
    rows=load(parent)
    if (root/'summary.json').exists():return
    (root/'plan.md').write_text(now()+"""
父轮 tagpath-0.6 与 1.7。若效应主要来自编号位置被读取的机会，K 单换应超过 V 单换；若主要是值所携带的内容，V 单换应超过 K 单换。允许非线性互作。用同 16 道开发题，两方向、全层和后半层，邻位已在父轮测试，交互变化差超过 1 logit 视为值得预测。另以只换最后七层探索定位，16 × 9 次前向，两个尺寸。""",encoding='utf8')
    specs=[(label+'_'+proj,lo,28,proj) for label,lo in [('all',0),('late',14),('end',21)] for proj in ('K','V','KV')]
    save(root/'manifest.json',dict(**env(t),windows=specs,parent=parent,source=sha(Path(__file__).read_bytes())))
    lab=labels(t,'=')
    suffix=t.encode('</think>\n\nFINAL',add_special_tokens=False)
    results=[];start=time.perf_counter()
    for key,group in grouped(rows,lambda r:r['q']['id']).items():
        q=group[0]['q'];bank={(r['source'][-1],r['c']):r for r in group}
        seqs=[];order=[]
        for target in ('h','k'):
            for tag in ('n',target):
                # same tag, donors n and target, removal, insertion and self exchange
                pair=[bank[tag,c]['prompt']['ids']+bank[tag,c]['prefix'] for c in ('n',target)]
                assert sum(i!=j for i,j in zip(*pair))==1
                seqs.extend([pair[0],pair[1],pair[1],pair[0],pair[1]])
                order.append([target,tag])
        assert len(set(map(len,seqs)))==1
        ids,pos,bias,_=batch_inputs([s+suffix for s in seqs],m.device,m.dtype)
        tagpos=len(seqs[0])-2
        for name,lo,hi,which in specs:
            ix=tagpos
            def splice(mod,args,out):
                u=out.clone()
                # same-token donors, original positions preserved
                u[2::5,ix]=out[0::5,ix]
                u[3::5,ix]=out[1::5,ix]
                u[4::5,ix]=out[1::5,ix]
                return u
            handles=[proj.register_forward_hook(splice) for layer in m.model.layers[lo:hi] for proj in ([layer.self_attn.k_proj] if which=='K' else [layer.self_attn.v_proj] if which=='V' else [layer.self_attn.k_proj,layer.self_attn.v_proj])]
            try:
                v=vector(forward(m,ids,pos,bias,use_cache=False).logits[:,-1],lab).tolist()
            finally:
                for handle in handles:handle.remove()
            effects=[]
            for j,(target,tag) in enumerate(order):
                block=v[5*j:5*j+5];assert block[1]==block[4]
                if name=='layer0':assert block[0]==block[3] and block[1]==block[2]
                y=L.index(q['y']);z=L.index(q[target])
                a,b,c,d,_=[u[z]-u[y] for u in block]
                effects.append([b-a,b-c,d-a,block[1][z+4]-block[2][z+4]])
            contrast=[(b-a+d-c)/2 for a,b,c,d in zip(*effects)]
            results.append(dict(id=key,window=name,position=ix,order=order,contrast=contrast,outputs=v))
        save(root/'rows'/(key+'.json'),results[-len(specs):])
        print(now(),key)
    out={name:{metric:ci(r['contrast'][i] for r in g) for i,metric in enumerate(['I','remove','insert','p_remove'])} for name,g in grouped(results,lambda r:r['window']).items()}
    tab={(r['id'],r['window']):r['contrast'] for r in results}
    for label in ('all','late','end'):
        for metric,index in [('remove',1),('insert',2)]:
            vs=[tuple(tab[q,label+'_'+p][index] for p in ('K','V','KV')) for q,w in tab if w=='all_K']
            out[label+'_KminusV_'+metric]=ci(k-v for k,v,both in vs)
            out[label+'_synergy_'+metric]=ci(both-k-v for k,v,both in vs)
    save(root/'summary.json',dict(stats=out,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    print(out)
if __name__=='__main__':run(tok(),model(backend='eager'))

