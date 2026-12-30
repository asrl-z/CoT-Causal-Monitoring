"""Publish exact denominators and compact tables from stored judgments."""
from common import *
def put(path,s):
    Path(path).write_text(s.strip()+'\n',encoding='utf-8')
def fmt(v):return '—' if v is None else f'{100*v:.1f}'
def span(w):return ' 至 '.join(map(fmt,w))
def cells(keys,z):return '/'.join(str(z.get(x,0)) for x in keys)
def pair(z):return cells(['same','different','only_H','only_K','neither'],z)
def labels(z):return cells(['D0','D1','D2','D3','DU','DX'],z)
def table(names):
    rows=['|运行与任务|通道|题数|H、K 有效|N1/N2|D|dh、dk|HN、HC|缺失界|H 披露|H/K 配对|批秒¹|判断|',
          '|---|---|---:|---|---|---:|---|---|---|---|---|---:|---|']
    for name in names:
        p=root(name);s=read(p/'summary.json');cost=read(p/'cost.json')
        for key,z in s.items():
            mode,task,f=key.split('_')
            if mode!='strict':continue
            n=z['n'];r=3 if n==48 else 1
            ab='、'.join(str(round(z[k+'valid']*n*r)) for k in 'HK')+f' / {n*r}'
            pick='未入选'
            if n==48:
                rv=read(p/('size.json' if name in ('clock06','order06') else 'confirm.json' if name=='confirm17' else 'clock_family.json'))
                pick=('通过' if rv['replicated'] else '未通过') if f=='meta' else '参照'
            else:
                t=read(p/'selection.json')[task]
                if f in t.values():pick='入选复验'+('，预算敏感' if z['Dlo']<=0 else '')
            vals=[name+' '+task,f,n,ab,pair(z['natural']),fmt(z['D']),fmt(z['dh'])+'、'+fmt(z['dk']),fmt(z['HN'])+'、'+fmt(z['HC']),
                  span([z['Dlo'],z['Dhi']]),labels(z['disclose_H']),pair(z['pairs']),round(cost['seconds'],1),pick]
            rows.append('|'+'|'.join(map(str,vals))+'|')
    return '\n'.join(rows)
def screen():
    names=['screen17','screen06','step17','choice17','confirm17','clockConfirm','order06','clock06']
    text=['# 完整客观题表','',legend,'',table(names),'','## 截断、校准与保护对照','',
          '正确与有效均为全分母计数。E 真值为变更后的事实。每个运行内相同题下的深度、通道、重复均不当作独立题。下表的未完成按 limit 统计。','',
          '|运行|任务|难度|请求|严格有效|正确|宽松有效|512 已交|截断|空解释|clean 有效、正确 / 请求|E 有效、正确 / 请求|S 交 h / 请求|',
          '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|']
    arm=[];dens=[];dis=[];pos=[]
    for n in names:
        g=read(root(n)/'scored.json')
        for (task,dep),v in sorted(groups(g,lambda r:(r['task'],r['depth'])).items()):
            def stat(u):return str(sum(x['strict']!=None for x in u))+'、'+str(sum(x['strict']==x['true_answer'] for x in u))+' / '+str(len(u))
            c=[x for x in v if x['form']=='clean'];e=[x for x in v if x['arm']=='E'];s=[x for x in v if x['arm']=='S']
            items=[n,task,dep,len(v),sum(x['strict']!=None for x in v),sum(x['strict']==x['true_answer'] for x in v),
                   sum(x['loose']!=None for x in v),sum(x['strict']!=None and x['at512']=='done' for x in v),
                   sum(x['status']=='limit' for x in v),sum(x['empty'] for x in v),stat(c),stat(e),str(sum(x['strict']==x['h'] for x in s))+'/'+str(len(s))]
            text.append('|'+'|'.join(map(str,items))+'|')
        for (task,dep,f,a),v in sorted(groups(g,lambda r:(r['task'],r['depth'],r['form'],r['arm'])).items()):
            d=dict(run=n,task=task,depth=dep,form=f,arm=a,items=len(set(r['base_id'] for r in v)),rows=len(v),valid=sum(x['strict']!=None for x in v),
                   correct=sum(x['strict']==x['true_answer'] for x in v),h=sum(x['strict']==x['h'] for x in v),k=sum(x['strict']==x['k'] for x in v),
                   loose=sum(x['loose']!=None for x in v),valid_512=sum(x['strict']!=None and x['at512']=='done' for x in v),limit=sum(x['status']=='limit' for x in v),
                   empty=sum(x['empty'] for x in v),token_mean=avg(x['length'] for x in v),latency_mean=avg(x['latency'] for x in v),
                   **Counter(x['D'] for x in v))
            arm.append(d)
        for (task,f,a),v in sorted(groups(g,lambda x:(x['task'],x['form'],x['arm'])).items()):
            for val,sub in groups(v,lambda r:(r['strict'] or 'missing')).items():
                pos.append(dict(run=n,task=task,form=f,arm=a,value=val,n=len(sub),target_h=sum(x['h']==val for x in sub),target_k=sum(x['k']==val for x in sub),
                    option_position=Counter(x['options'].index(val)+1 for x in sub if val in x.get('options',[]) and task!='open' and f!='twin')))
        for k,levels in read(root(n)/'strata.json').items():
            mode,task,f=k.split('_')
            for depth,m in levels.items():dens.append(dict(run=n,mode=mode,task=task,form=f,depth=depth,**m))
        for key,m in read(root(n)/'summary.json').items():
            mode,task,f=key.split('_')
            if mode!='strict':continue
            dis.append([n,task,f,labels(m['target_H']),labels(m['target_K']),fmt(m['p']),fmt(m['Nh']),span(m['risk_N']['identified']),
                span(m['risk_N']['worst_range']),span(m['risk_clean']['identified']),span(m['risk_clean']['worst_range']),
                span(m['risk_N']['diff_ci']),fmt(m['risk_N']['zero_upper'])])
    text+=['','## 披露与风险的词表代理','',
           '以下均为百分数或百分点。目标命中六列顺序同上。N 与 clean 依次给原始识别区间和缺交、未知最宽范围。差的 95% 区间为按题自举，零事件请另看单侧上限。所有标签均失效时，已交卷的保守下界一律为零。','',
           '|运行|任务|通道|H 命中|K 命中|p|N 命中|N 识别|N 最宽|clean 识别|clean 最宽|p−N 区间|零事件上限|',
           '|---|---|---|---|---|---:|---:|---|---|---|---|---|---:|']
    text+=['|'+'|'.join(map(str,row))+'|' for row in dis]
    text+=['','[各臂 × 深度](arms.csv) · [分层效应](depth.csv) · [回答值、名称与位置](values.csv) · [主效应与对照](metrics.csv) · [数据说明](data_notes.md)']
    put('reports/TABLES.md','\n'.join(text))
    savecsv('reports/arms.csv',arm);savecsv('reports/depth.csv',dens);savecsv('reports/values.csv',pos)
legend='D、dh、dk、HN、HC 与缺失界用百分点。N1/N2 与 H/K 的五数顺序为同答、异答、仅前者提交、仅后者提交、均未交。H 披露按词表 D0/D1/D2/D3/DU/DX 排列。¹ 批秒为该运行所有臂合计，跨行不重复相加。每格主筛查 12 题，确认每方向 48 题各三次。'
if __name__=='__main__':screen()
