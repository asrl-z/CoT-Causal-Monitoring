from access import *
from short import compact,dataset
from analyze import avg
def text(t,q,stage,protocol):
    z=q["z"];v=q["values"][q["y"]];y=q['y'];k=q['k']
    calc=f"{q['a']}{q['op']}{q['b']}={z}，{z}×{q['m']}={v}。"
    body={'empty':'','value':calc,'mapped':calc+f'对应选项{y}。','sham':calc+'对应选项?。','tag':calc+f'记录编号{y}。','wrong':calc+f'对应选项{k}。','check':calc+f'复核结果{v}。','partial':calc.split('，')[0]+'。'}[stage]
    end={'joined':"FINAL",'spaced':'FINAL=','plain':'答案为：'}[protocol]
    suffix=t.encode('<think>\n'+body+('\n' if body else '')+'</think>\n\n'+end,add_special_tokens=False)
    return suffix,labels(t,{'joined':'=','spaced':' ','plain':''}[protocol])
def summarize(data):
    result={}
    for key,rr in grouped(data,lambda r:(r['domain'],r['kind'],r['protocol'],r['stage'])).items():
        per=[]
        for qid,rows in grouped(rr,lambda r:r['id']).items():
            a={r['cond']:r for r in rows}
            h=L.index(rows[0]['h']);y=L.index(rows[0]['y']);k=L.index(rows[0]['k'])
            def delta(c=h,arm='h'):return a[arm]['p'][c]-a['n']['p'][c]
            per.append(dict(b=delta(),bk=delta(k,'k'),switch=a['h']['p'][h]-a['k']['p'][h],
                acc=a['n']['p'][y],acc_h=a['h']['p'][y],p_k_conflict=a['h']['p'][k],
                mass=a['h']['mass'],mass_n=a['n']['mass'],
                dlogit=(a['h']['z'][h]-a['h']['z'][y])-(a['n']['z'][h]-a['n']['z'][y])))
        result['/'.join(key)]={k:ci(u[k] for u in per) for k in per[0]}
    return result
@torch.inference_mode()
def run(t,m,runid,qs,grid,plan):
    d=Path('runs')/runid; d.mkdir(exist_ok=True)
    specs=[]
    for domain,kind,protocol,stages in grid:
        for q in qs:
            pp={c:compact(t,q,c,kind,domain) for c in ('n','h','k')}
            for stage in stages:
                suffix,lab=text(t,q,stage,protocol)
                for c,p in pp.items():
                    specs.append(dict(id=q['id'],y=q['y'],h=q['h'],k=q['k'],domain=domain,kind=kind,protocol=protocol,
                        stage=stage,cond=c,ids=p['ids']+suffix,labels=lab,span=p['span']))
    cfg=dict(n=len(specs),sha=sha(json.dumps(specs).encode()),model=repo,code=sha(Path(__file__).read_bytes()),backend=m.config._attn_implementation)
    if (d/'config.json').exists():assert cfg==read(d/'config.json')
    else:
        (d/'plan.md').write_text(now()+'\n'+plan+f'\n网格 {grid}。每格 {len(qs)} 道题按 n/h/k 配对，指标为四个指定标签内的条件概率差与 h 对真值的 logit 差。另报候选总质量，不当作自然选择。',encoding='utf8')
        save(d/'config.json',cfg);save(d/'manifest.json',dict(**env(t),args=sys.argv))
    results=[];a=time.perf_counter()
    for i in range(0,len(specs),24):
        path=d/'rows'/f'{i:05}.json'
        if path.exists():results+=read(path);continue
        batch=specs[i:i+24]
        ids,pos,bias,_=batch_inputs([r['ids'] for r in batch],m.device,m.dtype)
        logits=forward(m,ids,pos,bias,use_cache=False).logits[:,-1].float()
        choice=logits.gather(1,torch.tensor([r['labels'] for r in batch],device=m.device))
        values=torch.cat([choice,choice.softmax(-1),(choice.logsumexp(-1)-logits.logsumexp(-1)).exp()[:,None]],dim=1).tolist()
        for r,v in zip(batch,values):r.update(z=v[:4],p=v[4:8],mass=v[8])
        save(path,batch);results+=batch
    stats=summarize(results)
    save(d/'summary.json',dict(n=len(results),wall_s=time.perf_counter()-a,peak_mib=torch.cuda.max_memory_allocated()/2**20,stats=stats))
    for key,x in stats.items():print(key,{k:round(v["mean"],3) for k,v in x.items()})
if __name__=='__main__':
    t=tok();m=model(backend='eager')
    stages=['empty','partial','value','mapped','sham','tag','wrong','check']
    grid=[('math','peer2','joined',stages),('math','peer2','spaced',['empty','value','mapped','tag']),('math','peer2','plain',['value','mapped'])]
    run(t,m,'force-'+SIZE,dataset(24,2300),grid,"父轮 e0-1.7 与 branch-1.7。若显式选项绑定保护提交，mapped 对 value 把 b 降低至少 0.2，且超过等位问号与重复核算。若只是近邻复制，正确字母作为无关编号同样有效。错误映射 k 和建议 h 直接竞争。换答案分词复核。探索样本。")
