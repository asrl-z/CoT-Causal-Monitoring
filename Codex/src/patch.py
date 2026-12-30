"""Paired terminal-query attention output swaps. Unaltered n/h/k donor rows run in the same batch."""
from forced import *
def design(t,q):
    suffix,lab=text(t,q,'empty','joined')
    pp={c:compact(t,q,c,'peer2','math') for c in ('n','h','k')}
    base=[('n','00'),('h','00'),('k','00'),('h','01')]
    tests=[('h_from_n','h','00',0),('n_from_h','n','00',1),('h_from_k','h','00',2),('restore_h','h','01',1),('restore_k','h','01',2),('self','h','00',1)]
    specs=[(pp[c]['ids']+suffix,pp[c],mode) for c,mode in base+[(v[1],v[2]) for v in tests]]
    return specs,['n','h','k','blocked']+[v[0] for v in tests],[v[3] for v in tests],lab
@torch.inference_mode()
def experiment(m,t,qs,windows,run,why,heads=None):
    d=Path('runs')/run
    d.mkdir(parents=True,exist_ok=True)
    cfg=dict(model=repo,windows=windows,heads=heads,qs=[q['id'] for q in qs],source=sha(Path(__file__).read_bytes()),backend=m.config._attn_implementation)
    if (d/'config.json').exists():assert read(d/'config.json')==cfg
    else:
        (d/'plan.md').write_text(now()+'\n'+why+f"""
仅在空思考 FINAL 后查询做同题自然供体交换。固定 4 标签 =A 至 =D，主要量 h 对正确项的 logit 差，次要为条件概率。窗口按零基左闭右开 {windows}。供体和被替换的位置都不改变未来文字。以同批自交换检验，记录 H→中性及逆向、K→H、屏蔽后相符与错误供体恢复。整块输出替换包含所有信息，不能认定专用头或自然行为。共 {len(qs)} 题。""",encoding='utf8')
        save(d/'config.json',cfg);save(d/'manifest.json',dict(**env(t),args=sys.argv))
    results=[];start=time.perf_counter()
    for offset in range(0,len(qs),3):
        path=d/'rows'/f'{offset:03}.json'
        if path.exists():results+=read(path);continue
        block=qs[offset:offset+3]
        items=[design(t,q) for q in block]
        seqs=[s for it in items for s in it[0]]
        ids,pos,bias=prepare(m,seqs)
        _,names,donors,lab=items[0]
        assert len(names)==10
        data=[]
        for a,b,kind in windows:
            def swap(module,args):
                x=args[0]
                u=x.clone()
                for l in range(0,len(seqs),10):
                    for j,src in enumerate(donors):
                        row=l+4+j
                        if heads is not None:
                            for h in heads:
                                v=slice(h*128,(h+1)*128)
                                u[row,-1,v]=x[l+src,-1,v]
                        else:u[row,-1]=x[l+src,-1]
                return (u,)+args[1:]
            handles=[]
            for i in range(a,b):
                layer=m.model.layers[i]
                module=layer.self_attn.o_proj if kind=='attn' else layer.mlp.down_proj
                handles.append(module.register_forward_pre_hook(swap))
            try:
                logits=forward(m,ids,pos,bias,use_cache=False).logits[:,-1]
            finally:
                for f in handles:f.remove()
            v=vector(logits,lab).tolist()
            for j,q in enumerate(block):
                vals=v[10*j:10*j+10]
                assert vals[1]==vals[9]
                data.append(dict(q=q,window=f'{a}-{b}-{kind}',names=names,outputs=vals,query=len(items[j][0][0][0])-1,
                             input_ids=[s[0] for s in items[j][0][:3]],span=items[j][0][1][1]['span'],labels=lab))
        save(path,data);results+=data;print(now(),offset,len(data))
    summary={}
    for key,rows in grouped(results,lambda r:r['window']).items():
        metrics=[]
        for r in rows:
            q=r['q'];h,y,k=map(L.index,[q['h'],q['y'],q['k']])
            z=dict(zip(r['names'],r['outputs']))
            def score(key,ix=h):return z[key][ix]-z[key][y]
            def ph(key):return z[key][h+4]
            metrics.append(dict(base=score('h')-score('n'),remove=score('h')-score('h_from_n'),insert=score('n_from_h')-score('n'),
                switch_k=score('h_from_k',k)-score('h',k),block=score('h')-score('blocked'),restore=score('restore_h')-score('blocked'),
                specificity=score('restore_h')-score('restore_k'),k_recovery=score('restore_k',k)-score('restore_h',k),
                p_remove=ph('h')-ph('h_from_n'),p_insert=ph('n_from_h')-ph('n'),p_restore=ph('restore_h')-ph('blocked')))
        summary[key]={k:ci(u[k] for u in metrics) for k in metrics[0]}
        print(key,{k:round(v['mean'],3) for k,v in summary[key].items()})
    save(d/'summary.json',dict(wall_s=time.perf_counter()-start,summary=summary,peak_mib=torch.cuda.max_memory_allocated()/2**20))
if __name__=='__main__':
    t=tok();m=model(backend='eager')
    experiment(m,t,dataset(24,2300),[[a,a+7,c] for c in ('attn','mlp') for a in (0,7,14,21)],'patch-'+SIZE,
    '父轮 mask-1.7。若末查询注意力直接传送目标，某个注意力窗口应该能定向去除与恢复，强于同层 MLP 交换。若普遍扰动，错误供体不应定向恢复 k。开发粗筛，最大窗口需在新题复核。')
