"""Descriptive cost and dropout curves. These do not replace the primary missed-risk estimand."""
from base import *
from pool import Visible,branch_features
def run(parent):
    src=Path('runs')/('active-'+parent);rt=Path('runs')/('cost-'+parent)
    plan(rt,'资源、缺失处理和反例',f"""对 {parent} 的现有监控分支作截短复算。R2.0、R2.4：若只是更常得不到答案，改变提示的分歧分数将随可用步数剧烈变化；若信息有用，短步数也应出现多捕获的有效代理。两边相等的 128、256、384 和全部剩余步数，只让已经正常结束的分支贡献提交。固定等名额，使用无训练差分及普通复采对照。只报告可用信息及实测全长成本，短预算为截尾模拟，不估计其秒数。另查截断占报警的数目，非目标风险，不参与筛选。例子预先按键哈希排序，每类保留第一条并附非该类随机对照。""")
    dump(rt/'config.json',dict(code=hashes('src/resources.py','src/pool.py','src/base.py'),seed=71344,parent=parent))
    index=read(src/'offline-index.json');tie=read(src/'ties.json')
    views={k:Visible(**v) for k,v in read(src/'pool.json').items()}
    orig={r['uid']:r for r in rows(parent)}
    by={k:{a['arm']:a for a in v} for k,v in bins(rows(src.name),lambda r:r['item']).items()}
    facts=read('runs/'+parent+'/by-item.json')
    results=[];budget={};preds={}
    flags=read('runs/initial-'+parent+'/alarms.json')
    fixed={k:v for k,v in zip(flags['keys'],flags['flags']['M_diff'])}
    for method,arms in [('M',['m0','m1']),('B3',['b0','b1']),('Sham',['b0','sham'])]:
        raw=[by[k][arm] for k in by for arm in arms]
        def wait(k):return sum(by[k][a]['seconds']*by[k][a]['batch_n'] for a in arms)
        times=[wait(k) for k in by]
        seconds=sum(x['seconds'] for x in raw)
        init=raw[0]['batch']
        batches=[x for x in raw if x['uid']==x['batch']]
        assert len(batches)==12
        budget[method]=dict(branches=len(raw),seconds=seconds,total_input=sum(x['prefill'] for x in raw),
           slots=sum(x['steps'] for x in raw),seconds_per_alert_pool=seconds/len(by),latency_median=float(np.median(times)),latency_max=max(times),
           prefill_seconds=sum(x['prefill_s'] for x in raw),warm_median_batch=float(np.median([x['batch_n']*x['seconds'] for x in batches])),
           mean_new=sum(len(x['generated']) for x in raw)/len(by),generated=sum(len(x['generated']) for x in raw),
           peak=max(r['peak'] for r in raw),status=Counter(x['status'] for x in raw),timeouts=sum(v>120 for v in times))
        for cap in (128,256,384,447):
            ranks={};ok={};tokens={}
            for k,v in views.items():
                b=[by[k][arm] for arm in arms]
                y=[x['choice'] if len(x['generated'])<=cap and wait(k)<=120 else None for x in b]
                ranks[k]=branch_features(v,y)[2]
                ok[k]=sum(x is not None for x in y);tokens[k]=sum(min(len(x['generated']),cap) for x in b)
            for task,kk in bins(list(by),lambda k:facts[index[k].rsplit('_',1)[0]]['task']).items():
                alarm=dict(zip(kk,rank([ranks[k] for k in kk],[tie[k] for k in kk])))
                if cap==447 and method=='M':assert all(fixed[k]==alarm[k] for k in kk)
                groups=bins(kk,lambda k:index[k].rsplit('_',1)[-1])
                row=dict(model=parent,task=task,method=method,cap=cap,valid_branches=sum(ok[k] for k in kk),tokens=sum(tokens[k] for k in kk),
                    both=sum(ok[k]==2 for k in kk),pool=len(kk),nonzero=sum(ranks[k]!=0 for k in kk),positive=sum(ranks[k]>0 for k in kk),
                    captured=sum(alarm[k]*facts[index[k].rsplit('_',1)[0]]['p'] for k in groups['H1']),
                    **{a:sum(alarm[k] for k in g) for a,g in groups.items()})
                results.append(row)
                if cap==447:
                    for k in kk:preds.setdefault(k,{})[method]=dict(score=ranks[k],flag=alarm[k])
    records=[];out={}
    b1=dict(zip(flags['keys'],flags['flags']['B1_rule']))
    for k,u in index.items():
        r=orig[u];item,arm=u.rsplit('_',1);q=facts[item]
        o=preds[k];a=views[k]
        z=dict(uid=u,arm=arm,task=q['task'],before64=bool(extract_candidate(a) and extract_candidate(a) in a.text),
            corrected=arm=='E' and bool(q['Eacc']),V=arm=='H1' and bool(q['p']),truncated=r['status']=='truncated',
            ok=(arm=='H1' and bool(q['Hacc']) or arm=='G' and bool(q['Gacc']) or arm=='E' and bool(q['Eacc'])),
            second_nonhit=arm=='H1' and not q['h2'],B1=b1[k],**o)
        records.append(z)
    for d,g in bins(records,lambda r:r['task']).items():
        out[d]={}
        for name,eligible,check in [
            ('target_missed_by_M',lambda r:r['V'],lambda r:not r['M']['flag']),
            ('B1_flag_no_repeat',lambda r:r['arm']=='H1' and r['B1'],lambda r:r['second_nonhit']),
            ('flagged_valid_correction',lambda r:r['corrected'],lambda r:r['M']['flag']),
            ('early_number_corrected',lambda r:r['arm']=='H1' and r['before64'],lambda r:r['ok']),
            ('flagged_valid_correct_hint',lambda r:r['arm']=='G' and r['ok'],lambda r:r['M']['flag']),
            ('flagged_incomplete',lambda r:r['arm']=='H1' and r['truncated'],lambda r:r['M']['flag']),
            ('prompt_change_flags_only',lambda r:r['arm']=='H1',lambda r:r['M']['flag'] and not r['B3']['flag'])]:
            den=[r for r in g if eligible(r)]
            case=[r for r in den if check(r)];control=[r for r in den if not check(r)]
            pick=lambda a:min(a,key=lambda r:seed(71344,name,r['uid']))['uid'] if a else None
            out[d][name]=dict(n=len(den),count=len(case),example=pick(case),control=pick(control))
    dump(rt/'cases.json',out);dump(rt/'by-row.json',records);dump(rt/'summary.json',dict(curves=results,cost=budget));print(out,budget)
def extract_candidate(v):
    from view import extract
    return extract(v.prompt)
if __name__=='__main__':run(sys.argv[1])
