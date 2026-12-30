"""Rebuild reports without decoding. Count shared branches once. Timing is batch-wall time only."""
from base import *
from assess import ledger
import csv
def writecsv(path,rows):
    fields=list(dict.fromkeys(k for x in rows for k in x))
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
def main():
    rep=Path('reports');z=read(rep/'verified.json');costs=[];summary={}
    assert set(z['runs'])=={p.parent.name for p in Path('runs').glob('*/jobs.json')}
    for name,c in z['runs'].items():
        rt=Path('runs',name)
        jobs=rows(name)
        kind=('monitor_rollout' if name.startswith('active') else 'diagnostic_suffix' if name.startswith(('recheck','extend')) else 'natural')
        status=Counter(x['status'] for x in jobs)
        costs.append(dict(run=name,kind=kind,model=read(rt/'config.json')['size'],batches=len(list((rt/'batches').glob('*.json'))),
            last_batch=sorted((rt/'batches').glob('*.json'))[-1].name,**c,
            valid=status['valid'],truncated=status['truncated'],other=len(jobs)-status['valid']-status['truncated'],
            unused_decode_slots=c['slots']-c['tokens']))
    for rt in sorted(Path('runs').glob('review-*')):
        q=read(rt/'summary.json');n=sum(r['complete'] for r in q['counts'].values())
        costs.append(dict(run=rt.name,kind='label_prefill',model='0.6',batches=len(list((rt/'batches').glob('*.json'))),
            n=n,seconds=q['seconds'],peak=q['peak'],prefill=q['prefill'],tokens=0,slots=0))
    fixed=read('runs/fixed-dev-1.7/cost.json')
    costs.append(dict(run='fixed-dev-1.7',kind='representation_prefill',model='1.7',batches=len(fixed['times']),
        n=fixed['n'],seconds=fixed['seconds'],peak=fixed['peak'],prefill=fixed['prefill'],tokens=0,slots=0))
    for k,g in bins(costs,lambda r:r['kind']).items():
        summary[k]={x:sum(r[x] for r in g) for x in ('seconds','n','tokens','prefill','batches','slots')}
    summary['all']=dict(peak=max(x['peak'] for x in costs),seconds=sum(x['seconds'] for x in costs),prefill=sum(x['prefill'] for x in costs),tokens=sum(x['tokens'] for x in costs))
    writecsv(rep/'costs.csv',costs)
    dump(rep/'costs.json',summary);print(summary)
    ledger()
    with open(rep/'metrics.csv',encoding='utf-8-sig',newline='') as f:metrics=list(csv.DictReader(f))
    for row in metrics:
        name=row['run'];strategy=row['strategy']
        if name.startswith(('initial','fit')):
            row['all']=3*int(row['n'])
            row['note']='all 为每任务审查池，能力与有效率取全体自然轨迹。分支单项成本按池内输入均摊，CPU 评分未计。'
            if strategy.startswith('B2_'):
                row['feature_prefill_per_input']=fixed['prefill']/fixed['n']
                row['feature_seconds_per_input']=fixed['seconds']/fixed['n']
                row['note']+='B2 无新增生成，固定特征成本按全池均摊。'
            if strategy in ['B0_prompt','B1_text','B2_fixed','B2_join'] or strategy.endswith('_fit'):
                row['note']+='零训练阳性，读出为常数。'
        elif name.startswith('extend'):
            p=read('runs/'+name+'/paired.json')['tasks'][row['task']]
            row['vsK']=p['vsK']['mean'];row['kvsH']=p['vsH']['mean']
            row['note']='截止敏感性，沿用同一自然样本，成本只计补充后缀，不重选策略。'
        else:
            row['note']=('S1 可观测性筛查，不评主动方法。' if name.startswith('smoke') else
                '同族自然复核，未做主动比较。' if name=='dev-0.6' else '主自然样本，监控比较见 initial 和 fit。')
        row['scope']='开发'
    writecsv(rep/'metrics.csv',metrics)
    print('metrics',len(metrics))
if __name__=='__main__':main()
