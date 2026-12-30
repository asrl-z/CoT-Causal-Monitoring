"""Compare actual two-branch batch duration with the *entire* original batch as a generous time bound."""
from base import *
def report(parent):
    root=Path('runs')/('latency-'+parent)
    plan(root,'能否在交卷前等到检查',f"""R2.4 的时限反证。母轮 {parent}。若串行分支预算足以并行于原解码完成，至少相当一部分续写检查的等待时间应短于原批次全程。若检查本身更慢，使用整个原批次时间作为剩余时长宽松上限后，仍应频繁超时。只读复用相同 144 条和真实计时，比较 M、B3 和改写对照，单位是原实现完整批次。超过一半作为描述性警戒线。报告完整批上界、分支对耗时、至少多等的时间，不对逐条真实同步时延或并行硬件作外推。预热与首批分开，最多一次核对。""")
    src=Path('runs')/('active-'+parent)
    index=read(src/'offline-index.json')
    orig={r['uid']:r for r in rows(parent)}
    act=rows(src.name)
    costs=read('runs/initial-'+parent+'/costs.json')
    by={k:{r['arm']:r for r in a} for k,a in bins(act,lambda r:r['item']).items()}
    warm=act[0]['batch'];cold=rows(parent)[0]['batch']
    data=[];total={}
    for k,uid in index.items():
        x=orig[uid];duration=x['batch_n']*x['seconds']
        for method,arms in [('M',['m0','m1']),('B3',['b0','b1']),('Sham',['b0','sham'])]:
            a=[by[k][arm] for arm in arms]
            wait=sum(r['seconds']*r['batch_n'] for r in a)
            assert abs(wait-costs[k][method][2])<1e-8
            data.append(dict(uid=uid,key=k,method=method,orig_batch=x['batch'],active_batches=[r['batch'] for r in a],
                orig_s=duration,check_s=wait,longer=int(wait>duration),excess=max(0.,wait-duration),
                after_warmup=x['batch']!=cold and all(r['batch']!=warm for r in a),
                remaining=len(x['generated'])-len(a[0]['prefix'])))
    for name,g in bins(data,lambda x:x['method']).items():
        for mode,y in [('full',g),('warm',[x for x in g if x['after_warmup']])]:
            k=name+'_'+mode
            total[k]=dict(n=len(y),n_over=sum(x['longer'] for x in y),
                batches=len(set(tuple(x['active_batches']) for x in y)),
                **{f:np.quantile([x[f] for x in y],[0,.5,1]).tolist() for f in ('orig_s','check_s','excess','remaining')})
            print(k,total[k])
    dump(root/'by-row.json',data);dump(root/'summary.json',total)
    dump(root/'config.json',dict(code=hashes('src/latency.py'),parent=parent,inputs=digest(costs)))
if __name__=='__main__':report(sys.argv[1])
