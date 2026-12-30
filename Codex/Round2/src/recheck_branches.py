"""Run the same single budget stress test on all unfinished scoring branches. No selection on score."""
from stream import *
PARENT='active-dev-1.7'
NAME='recheck-dev-1.7'
ROOT=Path('runs')/NAME
def calculate():
    src=Path('runs')/PARENT
    active=rows(PARENT);extra=rows(NAME)
    follow={x['uid']:x for x in extra}
    assert set(follow)=={r['uid'] for r in active if r['status']=='truncated'}
    allrows={}
    for r in active:
        x=follow.get(r['uid'])
        if x:
            assert x['prefix']==r['prefix']+r['generated'] and x['prompt']==r['prompt']
            assert len(x['prefix'])==512 and x['role']=='diagnostic' and r['rng']!=x['rng']
        allrows[r['uid']]=x if x else r
    idx=read(src/'offline-index.json');views=read(src/'pool.json');ties=read(src/'ties.json')
    tab=read('runs/status-dev-1.7/by-row.json')
    arms={'M':('m0','m1'),'B3':('b0','b1'),'Sham':('b0','sham')}
    data=[]
    for r in tab:
        a,b=arms[r['name']];k=r['key']
        assert idx[k]==r['uid'] and r['candidate']==extract(views[k]['prompt'])
        x,y=[allrows[k+'_'+s] for s in (a,b)]
        same=x['choice']==y['choice']
        valid=x['choice'] is not None and y['choice'] is not None
        score=int(r['candidate']==x['choice'])-int(r['candidate']==y['choice'])
        data.append(dict(key=k,uid=r['uid'],task=r['task'],arm=r['arm'],name=r['name'],was_positive=r['positive'],
            before_both=r['both'],after_both=valid,positive=score==1,score=score,changed=valid and not same,
            confirmed=valid and score==1,resolved=valid and same,first=x['choice'],second=y['choice']))
    for (d,m),g in bins(data,lambda x:(x['task'],x['name'])).items():
        flags=rank([x['score'] for x in g],[ties[x['key']] for x in g])
        for r,a in zip(g,flags):r['new_rank_flag']=a
    def summarize(g):
        return dict(n=len(g),**{f:sum(r[f] for r in g) for f in ('was_positive','before_both','after_both','positive','confirmed','changed','new_rank_flag')},
            old_resolved=sum(r['was_positive'] and r['resolved'] for r in g),
            old_confirmed=sum(r['was_positive'] and r['confirmed'] for r in g),
            old_unknown=sum(r['was_positive'] and not r['after_both'] for r in g),
            new_E=sum(r['new_rank_flag'] and r['arm']=='E' for r in g))
    s={n:summarize(g) for n,g in bins(data,lambda r:r['name']).items()}
    print(s)
    by={'_'.join(k):summarize(g) for k,g in bins(data,lambda r:(r['task'],r['name'],r['arm'])).items()}
    dump(ROOT/'by-row.json',data);dump(ROOT/'summary.json',dict(total=s,strata=by,
        status=Counter(r['status'] for r in allrows.values()),extra_budget=read(ROOT/'cost.json')))
def main():
    assert SIZE=='1.7'
    plan(ROOT,'监控分支的截止反证',"""R2.0 与 R2.4。额外问题是改变建议的正差分是否代表会持续的答案变化，会否额外挤占有效更正的名额。512 时 M 的 16 条正差分全部只有第一条提交，不能挑这些正例单独追踪。和自然预算反证一样，仅一次把 720 分支所有未完成者共 199 条重新预填，独立后缀上限 1024，总上限 1536。按相同剩余上限覆盖 M、原题复采、假干预。若只是迟交，原正差分至少 75% 变为同一提交；若有持续影响，至少 25% 应在两边提交后仍有定向差异，且超过普通复采。给出两边有效、改答、定向变化、未知以及固定每域 14 名额的 E 负担变化。不给不完整者虚构答案。仅测分支信息可靠性，不改 512 主比较、不计作检测增益、无进一步加长。批 13，主动分支未被原轨迹后缀替换，不使用后续诊断选策略。""")
    if 'recount' not in sys.argv:
        jobs=[job(NAME,r['item'],r['arm'],'diagnostic',r['prompt'],r['prefix']+r['generated'],parent_uid=r['uid']) for r in rows(PARENT) if r['status']=='truncated']
        assert len(jobs)==199 and all(len(q['prefix'])==512 for q in jobs)
        random.Random(seed(NAME,'order')).shuffle(jobs)
        t=tok();m=model();b=13;e=engine_for(t,m,b,1664)
        runjobs(t,m,NAME,jobs,1536,b,e,hashes('src/recheck_branches.py'))
    calculate()
if __name__=='__main__':main()
