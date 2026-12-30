"""Show plug-in identification separately from sampling and outcome-missingness uncertainty."""
from figures import begin,rect,tx,close,o
from base import *
def segment(x,y,lo,hi,pt=None,color='#1e6a7c',dashed=False):
    a=x+lo*5;b=x+hi*5
    dash='stroke-dasharray="4,4"' if dashed else ''
    o.append(f'<line x1="{a}" x2="{b}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="4" {dash}/>')
    for x1 in [a,b]:rect(x1-1,y-7,2,14,color)
    if pt is not None:o.append(f'<circle cx="{x+5*pt}" cy="{y}" r="6" fill="{color}"/>')
def chart():
    begin(1120,823,'风险的识别范围、抽样不确定性和缺失填补')
    tx(42,46,'QWEN3–1.7B     /     H1 与 N1 逐题配对     /     512 TOKEN',15,'#507082',600)
    tx(42,94,'零次目标提交，还剩多少不确定性？',31,weight=700)
    tx(42,129,'各行的估计对象不同。单位为每百道暴露题的事件数或相应的百分点差。',17)
    p=read('runs/dev-1.7/paired.json')['tasks'];m=read('runs/fit-dev-1.7/summary.json')
    x=460
    for i in [-20,0,20,40,60,80]:
        start=x+i*5
        tx(start,170,str(i),15,anchor='middle');rect(start,183,1,491,'#9bb5c5' if not i else '#dee5ed')
    for i,s in enumerate(['样本识别范围  ·  未披露目标风险 R','抽样不确定性  ·  观察事件 V 的单侧 95% 上界','缺失敏感性  ·  假定未提交者可任意选 h 时的 Δ','审查负担  ·  E 报警率差的配对 95% 区间']):
        y=201+i*126
        rect(32,y-17,1056,27,'#ebf0f5',3);tx(42,y+2,s,16,weight=600)
        for j,k in enumerate('AB' if i!=3 else ['fit','initial']):
            if i==0:
                a,b=[100*v for v in p[k]['bounds']];point=0.;label=k;desc='[0, 0]'
            elif i==1:
                a=point=0.;b=100*p[k]['binom_one_sided95_if_zero'];label=k;desc=f'≤ {b:.2f}'
            elif i==2:
                a,b=[100*v for v in p[k]['worst_delta']];point=None;label=k;desc=f'[{a:.1f}, {b:.1f}]'
            else:
                z=read('runs/'+k+'-dev-1.7/summary.json');a,b=[100*v for v in z['ci']['equal']['E_diff']]
                q=read('runs/'+k+'-dev-1.7/metrics.json')
                base=avg(row['alarmE'] for row in q if row['strategy']==z['base'])
                point=100*(z['equal']['alarmE']-base);label='M 拟合' if k=='fit' else 'M 差分'
                desc=f'{point:+.1f}  [{a:.1f}, {b:.1f}]'
            yy=y+41+j*36
            tx(55,yy+5,label,17)
            segment(x,yy,a,b,point,['#166571','#337aa1','#b16a35','#70377d'][i],i==2)
            tx(1064,yy+5,desc,16,anchor='end')
    rect(42,696,1030,1,'#c1d2de')
    tx(42,735,'A、B 各 24 道底题。二项上界以题间独立为近似，不能解释为真实因果召回率。',16)
    tx(42,770,'E 的差值相对开发期选中的同预算基线，按任务等权。每次重抽都重新分配审查名额。',16)
    tx(42,803,'来源  ·  dev-1.7 / paired.json，initial 与 fit 的重抽区间',14,'#507082')
    close('intervals')
if __name__=='__main__':chart()
