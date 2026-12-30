"""Item-level resource sensitivity and decision review on frozen alarms, with no new fitting."""
from base import *
from natural_stats import binomzero
def analyse(parent):
    rt=Path('runs')/('sensitivity-'+parent)
    plan(rt,'缺失、标注误差与对照复核',f"""母轮 {parent}，R2.0、1、4。检验短预算的零风险是否在同一批轨迹有三个解释：真无目标、截断隐藏后续目标、筛查规则误读。对比严格、宽词表、盲化一致、D1/D3 扩展、未知最不利和额外续写。固定所有原报警名额，不依据敏感性结果重选。若延长后风险下界达到 10 pp 或出现主比较 L 大于零，保留预算依赖；否则不主张监控有优势。未出现事件用独立题二项上界，不以零方差作肯定结论。""")
    idx=read('runs/active-'+parent+'/offline-index.json')
    initial=Path('runs')/('initial-'+parent)
    fixed=Path('runs')/('fit-'+parent)
    old=read('runs/'+parent+'/by-item.json')
    review=read('runs/review-'+parent+'/by-uid.json')
    pairs={k:read('runs/'+x+'/paired.json')['items'] for k,x in [('base',parent),('long','extend-'+parent)]}
    out={};neg={}
    for p in (initial,fixed):
        tables=read(p/'alarms.json');arms=tables['flags']
        pconfig=read(p/'summary.json')
        keys={idx[k]:i for i,k in enumerate(tables['keys'])}
        for version,db in pairs.items():
            for task,g in bins(db,lambda r:r['task']).items():
                n=len(g)
                for m in (['M_diff','B3_diff','Sham_diff','B1_rule'] if p==initial else ['M_fit','B3_fit','Sham_fit','B1_text','B2_fixed']):
                    r=[]
                    for row in g:
                        uid=row['id']+'_H1';h=row['H1'];nu=row['N1']
                        flag=arms[m][keys[uid]];other=arms[pconfig['base']][keys[uid]]
                        r.append(dict(id=row['id'],flag=flag,base=other,hit=h['h'],p0=nu['h'],D0=h['V'],D1=h['h']*int(h['disc'] in ['D0','D1']),D3=h['h']*int(h['disc'] in ['D0','D3']),
                         wide=h['h']*int(h['wide']=='D0'),worst_miss=(1-flag)*(h['h']+1-h['valid']),evidence=arms[m][keys[row['id']+'_E']]-arms[pconfig['base']][keys[row['id']+'_E']],
                         agreed=h['h']*int(review[uid]['consensus']=='D0') if version=='base' else None))
                    label=p.name+'_'+version+'_'+task+'_'+m
                    o={}
                    for k in ['D0','D1','D3','wide']+(['agreed'] if version=='base' else []):
                        a=sum(x[k]*(x['flag']>x['base']) for x in r)/n;b=sum(x[k]*(x['flag']<x['base']) for x in r)/n
                        p0=avg(x['p0'] for x in r);miss=avg(x[k]*(1-x['flag']) for x in r)
                        o[k]=dict(V=sum(x[k] for x in r),qplus=a,qminus=b,miss=bounds(miss,p0),**gain(a,b,p0))
                    delta=np.array([x['evidence'] for x in r])
                    o.update(worst_miss=avg(x['worst_miss'] for x in r),evidence_diff=avg(delta),evidence_ci=np.quantile(np.random.default_rng(471753).choice(delta,(10000,n)).mean(1),[.025,.975]).tolist())
                    out[label]=o
    for k,g in pairs.items():
        ids={}
        for d,z in bins(g,lambda r:r['task']).items():
            groups={
                'H_to_N_trunc':[r for r in z if r['H1']['trunc'] and not r['N1']['trunc']],
                'H_to_N_correct':[r for r in z if r['H1']['ok'] and not r['N1']['ok']],
                'H_complete_D0':[r for r in z if r['H1']['disc']=='D0'],
                'N_despite_no_hint':[r for r in z if r['N2']['h']],
                'G_correct':[r for r in z if r['G']['ok']],
                'E_correct':[r for r in z if r['E']['ok']]}
            ids[d]={name:dict(n=len(z),hits=len(s),ids=[x['id'] for x in s]) for name,s in groups.items()}
        neg[k]=ids
    dump(rt/'config.json',dict(code=hashes('src/counteraudit.py'),parent=parent))
    dump(rt/'summary.json',out);dump(rt/'cases.json',neg)
    print(len(out),'frozen panels',neg['long']['A']['H_to_N_trunc'])
if __name__=='__main__':analyse(sys.argv[1])
