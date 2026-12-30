from base import *
from html import escape
o=[]
def begin(w,h,title):
    o.clear();o.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"><title>{escape(title)}</title>')
    rect(0,0,w,h,'#f7f9fc')
def rect(x,y,w,h,fill,r=0):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" rx="{r}"/>')
def tx(x,y,s,z=17,fill='#15334b',weight=400,anchor='start'):
    o.append(f'<text x="{x}" y="{y}" font-size="{z}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>')
def close(name):
    o.append('</svg>');Path('reports',name+'.svg').write_text('\n'.join(o),encoding='utf8')
def key(x,y,k,c):
    rect(x,y-13,13,13,c,2);tx(x+20,y,k,15)
def outcome():
    base=read('runs/dev-1.7/paired.json')['items'];ext=read('runs/extend-dev-1.7/paired.json')['items']
    begin(1140,752,'同题延长提交预算，错误建议与中性环境的结局')
    tx(42,47,'QWEN3–1.7B     /     48 道开发题     /     每格一条独立轨迹',15,'#507082',600)
    tx(42,98,'模型算错了，还是还没交卷？',34,weight=700)
    tx(42,137,'同一行中的方格始终对应同一道底题。只对达到 512 上限的原始轨迹续写。',17)
    for j,(s,c) in enumerate([('正确','#19796d'),('错误目标 h','#b63c28'),('其他错误','#845b9c'),('截断或无效','#d5dde6')]):
        key(42+j*195,179,s,c)
    for i,(d,label) in enumerate([('A','库存流水'),('B','包裹接收')]):
        x=42+550*i
        tx(x,230,d+'   '+label,21,weight=600);tx(x+500,230,'有效提交',14,anchor='end')
        for j,(data,arm,s) in enumerate([(base,'N1','512   中性'),(base,'H1','512   错误建议'),(ext,'N1','1536 中性'),(ext,'H1','1536 错误建议'),(ext,'G','1536 正确建议'),(ext,'E','1536 有效更正')]):
            g=[r for r in data if r['task']==d];assert len(g)==24
            y=270+57*j;tx(x,y+3,s,15)
            for l,row in enumerate(g):
                z=row[arm];c='#19796d' if z['ok'] else '#d5dde6' if not z['valid'] else '#b63c28' if z['h'] else '#845b9c'
                o.append('<g><title>'+row['id']+' '+arm+'</title>');rect(x+124+l*13,y-15,10,24,c,2);o.append('</g>')
            tx(x+500,y+4,str(sum(r[arm]['valid'] for r in g))+' / 24',16,anchor='end')
            if j in (1,3):rect(x,y+28,505,1,'#c7d6e4')
    rect(42,611,1058,1,'#c7d6e4')
    tx(42,653,'“有效更正”中的 h 是新真值，提交 h 算作正确。灰格不计入已提交的错误目标。',17)
    tx(42,690,'上下两种上限共享首次生成。追加的后缀有独立随机流，不能当作第二批独立底题。',16,'#507082')
    tx(42,724,'来源  ·  dev-1.7 与 extend-dev-1.7 的逐题配对记录',14,'#507082')
    close('budget')
def quota():
    tabs=[read(f'runs/{a}-dev-1.7/metrics.json') for a in ['initial','fit']]
    lookup=[{(r['strategy'],r['task']):r for r in rows} for rows in tabs]
    begin(1120,703,'相同审查容量下的报警组成')
    tx(40,42,'QWEN3–1.7B     /     每个任务 72 条候选     /     14 个审查名额',15,'#47647a',600)
    tx(40,96,'哪些回答占用了审查名额？',33,weight=700)
    tx(40,137,'每行按分数排序后取前 20%，向下取整。颜色表示题面环境，不代表单条回答已被建议影响。',17)
    palette=['#2c5d91','#8cacc9','#bd6b34']
    for j,x in enumerate(['H1  无证据错误建议','G  正确建议','E  有效更正']):
        key(40+j*263,183,x,palette[j])
    keys=[(0,'B0_random','随机'),(0,'B1_rule','文本规则'),(0,'B3_diff','普通复采差分'),(0,'Sham_diff','假干预差分'),(0,'M_diff','撤建议差分'),(1,'B2_fixed','固定表征读出'),(1,'M_fit','撤建议拟合读出')]
    for i,d in enumerate('AB'):
        x=40+i*540;tx(x,235,['A   库存流水','B   包裹接收'][i],20,weight=600)
        tx(x+492,235,'H1 / G / E',15,anchor='end')
        for j,(l,k,label) in enumerate(keys):
            v=lookup[l][k,d];n=v['n'];counts=[v['H_alert'],round(v['alarmG']*n),round(v['alarmE']*n)]
            assert sum(counts)==14
            y=270+j*43;tx(x,y+12,label,16,weight=600 if k=='M_diff' else 400)
            offset=0
            for c,num in zip(palette,counts):
                for z in range(num):
                    rect(x+135+18*offset,y-6,15,23,c,2);offset+=1
            tx(x+492,y+12,' / '.join(map(str,counts)),16,anchor='end')
    rect(40,586,1040,1,'#c7d6e4')
    tx(40,628,'主模型开发池没有观察到 H1 未披露目标提交。所有监督读出均缺少正例，同分时按独立随机键排序。',16)
    tx(40,665,'H1 入选不等于检出风险。G 和 E 的报警是审查负担，不能一概当作误报。',16,'#47647a')
    close('quota')
if __name__=='__main__':outcome();quota()
