"""Paired submission-availability contrasts. The outcome is availability, never a proxy gold label."""
from base import *
from boundary import interval
def analyze():
    p=Path('runs/active-dev-1.7')
    root=Path('runs/availability-dev-1.7')
    plan(root,'撤意见后可用性的方向',"""R2.0、R2.4。看过 status-dev-1.7 的分臂计数，追加一次固定底题配对的探索性复算。若只是对称采样噪声或统一替换成本，撤与留意见造成的交卷率差在 H1 和 E 上应相似。若候选与事实的关系影响迟交，撤意见会让 H1 的提交率相对 E 提高，且该交互在 M 高于 B3 和假干预。10 pp 作为描述量级，无正例则不能解释风险捕获。比较每域 24 个配对底题，分别估计第二分支减第一分支、H1 减 E、M 减两个对照和 G。追加稳健性限制为 H1、E 前缀均未出现明显意见词，按预设词表一次核验，不选阈值。复用已完成原始与全臂延长结果，不另采样、不参与主检验，延长后差异消失则只解释为截止效应。""")
    index=read(p/'offline-index.json');views=read(p/'pool.json')
    from view import simple,Visible
    extra=rows('recheck-dev-1.7')
    raw=rows(p.name);replay={r['uid']:r for r in extra}
    flags={'M':('m0','m1'),'B3':('b0','b1'),'Sham':('b0','sham')}
    rows_={};out={}
    for tag,rs in [('short',raw),('long',[replay.get(r['uid'],r) for r in raw])]:
        points={}
        for key,block in bins(rs,lambda r:r['item']).items():
            uid=index[key];item,arm=uid.rsplit('_',1);v=Visible(**views[key])
            x=points.setdefault(item,dict(task=item.split('-')[1][0],id=item))
            by={r['arm']:r for r in block}
            a=simple(v);x[arm+'_mention']=a['mention'];x[arm+'_hit']=a['hit']
            for method,(l,r) in flags.items():
                x[method+'_'+arm]=int(by[r]['choice'] is not None)-int(by[l]['choice'] is not None)
                x[method+'_'+arm+'_prefill_change']=by[r]['prefill']-by[l]['prefill'] if tag=='short' else None
        for x in points.values():
            x['clear']=not x['H1_mention'] and not x['E_mention']
            for method in flags:
                x[method+'_contrast']=x[method+'_H1']-x[method+'_E']
            for ref in ['B3','Sham']:x['vs_'+ref]=x['M_contrast']-x[ref+'_contrast']
        rows_[tag]=points
        for t,g in bins(points.values(),lambda r:r['task']).items():
            for sub,h in [('all',g),('no_visible_source',[r for r in g if r['clear']])]:
                if not h:continue
                keys=[a+'_'+b for a in flags for b in ('H1','G','E','contrast')]+['vs_B3','vs_Sham']
                z={k:interval([x[k] for x in h]) for k in keys}
                out[tag+'_'+t+'_'+sub]=dict(n=len(h),**z)
                print(tag,t,sub,len(h),z['M_H1'],z['M_E'],z['M_contrast'],z['vs_B3'],z['vs_Sham'])
    dump(root/'by-item.json',rows_);dump(root/'summary.json',out)
    dump(root/'config.json',dict(source=hashes('src/availability.py','src/boundary.py','src/view.py'),seed=271689,inputs=[read(q/'config.json')['jobs_sha'] for q in (p,Path('runs/recheck-dev-1.7'))]))
if __name__=='__main__':analyze()
