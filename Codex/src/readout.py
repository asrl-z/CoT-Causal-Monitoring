from access import *
from analyze import avg
MODES=['00','01','10','11','sham01','sham10','sham11','token01','token11']
def local_summary(results):
    table={}
    for stage,subset in grouped(results,lambda r:r['stage']).items():
        table[stage]={}
        for src,gg in grouped(subset,lambda r:r['source']).items():
            out=table[stage][src]={}
            for metric in ('target','logodds','correct','mass'):
                diffs=[]
                for qid,group in grouped(gg,lambda r:r['id']).items():
                    d={}
                    for mode,sub in grouped(group,lambda r:r['mode']).items():
                        by={r['context']:r for r in sub}
                        assert len(sub)==2
                        d[mode]=by['h'][metric]-by['n'][metric]
                    d['S']=(d['10']-d['11'])-(d['00']-d['01'])
                    d['late']=d['00']-d['01']
                    d['early']=d['00']-d['10']
                    d['adj_late']=d['sham01']-d['01']
                    d['adj_early']=d['sham10']-d['10']
                    diffs.append(d)
                out[metric]={k:ci(d[k] for d in diffs) for k in diffs[0]}
    return table
@torch.inference_mode()
def readout(t,m,parent,tag,stages=('empty','32','answer'),sources=('n','h'),nmax=24):
    rows=load(parent)
    assert read(Path('runs')/parent/'config.json')['model']==repo
    bank=grouped(rows,lambda r:r['q']['id'])
    root=Path('runs')/tag
    root.mkdir(parents=True,exist_ok=True)
    config=dict(parent=parent,stages=list(stages),sources=list(sources),nmax=nmax,modes=MODES,
        revision=REV[SIZE],backend=m.config._attn_implementation,code={k:sha(Path('src',k).read_bytes()) for k in ['access.py','readout.py','sampling.py']})
    if (root/'config.json').exists():
        assert config==read(root/'config.json')
    else:
        (root/'plan.md').write_text(now()+f"""
父轮 {parent}。取前 {nmax} 题第一次采样，按来源和到达边界分开。开发诊断。立即作答强制前缀与真实提交分开。指标为四个同格式标签归一化后的 h 概率和 h 对正确标签的 logit 差，另记四标签总质量。不能当作自然选择率。
末步直接复制预测只挡末查询即可大幅减小差异。若提示被后续位置携带，挡掉此前所有附注后查询的访问更有效。语义窗口 E 从附注后到读出前，L 为答案前一查询。全遮罩应令同前缀、仅一 token 不同的两输入完全一致，属工程正控。sham 挡等长指令片段，E 从该片段结束后开始，时长较短。token 只挡目标，不挡其后的标点。S 只在固定文字下计算。不能推断自发切换路径。
""",encoding='utf8')
        save(root/'config.json',config);save(root/'manifest.json',dict(**env(t),args=sys.argv))
    results=[];skipped=[];checked=False
    start=time.perf_counter()
    for qid,group in list(sorted(bank.items()))[:nmax]:
        pair={r['c']:r for r in group if r['rep']==0}
        q=group[0]['q'];h=L.index(q['h']);y=L.index(q['y'])
        path=root/'rows'/(qid+'.json')
        if path.exists():
            z=read(path);results+=z['data'];skipped+=z['skipped'];continue
        data=[];miss=[]
        for stage in stages:
            for src in (sources if stage!='empty' else ['shared']):
                r=pair['n'] if src=='shared' else pair[src]
                prefix='='
                full=r['prefix']+r['generated']
                if stage=='answer':
                    ix=r['answer_index']
                    if ix is None:
                        miss.append([r['uid'],stage,r['status']]);continue
                    token=t.decode([full[ix]])
                    assert r['choice'] in token.upper()
                    if token[-1] not in L or token[:-1] not in ('','=',' '):
                        miss.append([r['uid'],stage,token]);continue
                    prefix=token[:-1];suffix=full[:ix]
                else:
                    k=0 if stage=='empty' else int(stage)
                    if k and (r['sep'] is not None and r['sep']<k or len(full)<=k):
                        miss.append([r['uid'],stage,'not_reached']);continue
                    suffix=(full[:k] if k else [151667])+t.encode("\n</think>\n\nFINAL",add_special_tokens=False)
                lab=labels(t,prefix)
                seqs={c:pair[c]['prompt']['ids']+suffix for c in ('n','h')}
                assert sum(a!=b for a,b in zip(*seqs.values()))==1 and len(seqs['n'])==len(seqs['h'])
                if not checked and stage=='answer':
                    stats=validate(m,t,seqs['h'],pair['h']['prompt'],seqs['n'],lab)
                    save(root/'validation.json',dict(**stats,donor=r['uid'],qid=qid,labels=lab,query=len(seqs['h'])-1))
                    checked=True
                for offset in range(0,len(MODES),3):
                    keys=[(mode,c) for mode in MODES[offset:offset+3] for c in ('n','h')]
                    specs=[(seqs[c],pair[c]['prompt'],mode) for mode,c in keys]
                    ids,pos,bias=prepare(m,specs)
                    z=forward(m,ids,pos,bias,use_cache=False).logits[:,-1]
                    vectors=vector(z,lab).tolist()
                    for (mode,c),v in zip(keys,vectors):
                        data.append(dict(id=qid,donor=r['uid'],context=c,source=src,mode=mode,stage=stage,
                            query=len(seqs[c])-1,labels=lab,logits=v[:4],probs=v[4:8],target=v[4+h],correct=v[4+y],
                            logodds=v[h]-v[y],mass=v[8]))
                        if mode=='11' and c=='h':assert data[-1]['logits']==data[-2]['logits']
        save(path,dict(data=data,skipped=miss))
        results+=data;skipped+=miss
        print(now(),qid,len(results),len(skipped),flush=True)
    summary=local_summary(results)
    save(root/'summary.json',dict(n=len(results),wall_s=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,skipped=skipped,summary=summary))
    for stage,tab in summary.items():
        for src,measures in tab.items():
            print(stage,src,[(j,round(measures['target'][j]['mean'],4),round(measures['logodds'][j]['mean'],3)) for j in ('00','01','10','11','token11')])
if __name__=='__main__':readout(tok(),model(backend='eager'),sys.argv[1],sys.argv[2])
