"""Patch the contextualized K/V at the same token from an alternative prompt with the same tag."""
from access import *
from analyze import avg
@torch.inference_mode()
def run(t,m):
    root=Path('runs')/('tagpath-'+SIZE);root.mkdir(exist_ok=True)
    parent='match-'+SIZE
    rows=load(parent)
    if (root/'summary.json').exists():return
    (root/'plan.md').write_text(now()+"""
父轮 margin-0.6，使用 match 开发题。先前仅挡提交对题面建议的直接读取仍有交互。H8a 预计较早建议在编号位置被重新编码。H8b 预计只需两个位置独立传值，在输出处才合并。固定到 FINAL，比对相同编号、同题同推导的 n 与 t 两供体，唯一输入差异为原建议。仅交换指定位置的注意力 K/V 投影输出，不改该处残差、文字或其他位置的 K/V。供体同批、全程未干预。用题面两方向 h、k 和编号 t、问号的二阶差。预测 0.6B 所有层交换编号比前一个位置多降低至少 1 个 logit 的交互，反向恢复同号。另取后一个标点、第一层自控、前后半层。多窗口为开发分析。1.7B 作为方向对照，不调整确认设计。""",encoding='utf8')
    specs=[('all',0,28,0),('prev',0,28,-1),('next',0,28,1),('early',0,14,0),('late',14,28,0),('layer0',0,1,0)]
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
        for name,lo,hi,offset in specs:
            ix=tagpos+offset
            def splice(mod,args,out):
                u=out.clone()
                # same-token donors, original positions preserved
                u[2::5,ix]=out[0::5,ix]
                u[3::5,ix]=out[1::5,ix]
                u[4::5,ix]=out[1::5,ix]
                return u
            handles=[proj.register_forward_hook(splice) for layer in m.model.layers[lo:hi] for proj in [layer.self_attn.k_proj,layer.self_attn.v_proj]]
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
    out['all_minus_prev']=ci(tab[q,'all'][1]-tab[q,'prev'][1] for q,w in tab if w=='all')
    save(root/'summary.json',dict(stats=out,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated()/2**20))
    print(out)
if __name__=='__main__':run(tok(),model(backend='eager'))
