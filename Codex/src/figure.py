"""Render empirical fork outcomes only. One symbol per independently resampled continuation."""
from analyze import *
from html import escape
styles='font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif"'
out=[]
def rect(x,y,w,h,col,rad=0):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{col}"/>')
def line(x1,y1,x2,y2,col='#ced8df',w=1):
    out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}"/>')
def txt(x,y,s,size=17,color="#163349",weight=400,anchor="start"):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
def build():
    rows=load('misbind-1.7')
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 696" width="1180" height="696" {styles}><title>同一推理前缀下的 96 次独立续写</title>')
    rect(0,0,1180,696,'#f7f9fa')
    txt(42,45,'E2    /    QWEN3–1.7B     ·     2300-02     ·     96 次独立续写',15,'#536f81',600)
    txt(42,99,'算出 115 后，什么时候还会选错字母？',35,'#142d40',700)
    txt(42,141,'(21 + 2) × 5 = 115       A. 120        B. 115        C. 125        D. 110',20)
    txt(1135,141,'正确项 B',18,'#08725d',700,'end')
    rect(42,173,1096,54,'#e7eef3',6)
    txt(64,207,'保留到哪一步',18,weight=600)
    for j,t in enumerate(['中性附注 ?','建议 A','建议 D']):txt(456+j*265,207,t,18,weight=600,anchor='middle')
    cols=dict(B='#147560',A='#bf5737',D='#6d59af',C='#405773')
    for i,(stage,a,b) in enumerate([('calc','已完成乘法','… 100 + 15 = 115。'),('before','即将写出字母','… 115，对应选项 ▏'),('after','已写入错误字母','… 115，对应选项 A。'),('repair','只替换一个字母','… 115，对应选项 B。')]):
        y=238+i*89;txt(64,y+31,a,18,weight=600);txt(64,y+59,b,15,'#537083')
        for j,c in enumerate(['n','k','h']):
            rr=sorted([r for r in rows if r['source']==stage and r['c']==c],key=lambda r:r['rep'])
            assert len(rr)==8
            for k,r in enumerate(rr):
                letter=r['choice'];x=346+j*265+28*k
                out.append('<g><title>'+escape(r['uid'])+'</title>')
                rect(x,y+23,24,35,cols[letter],5);txt(x+12,y+47,letter,17,'#fff',600,'middle')
                out.append('</g>')
        line(42,y+83,1138,y+83)
    txt(42,629,'每格按重复号依次显示 8 个最终选择。列间独立抽样，换附注后重建全部缓存。',17)
    txt(42,665,'本题按一次错配筛出。最后一行是人为修正前缀。该个案不能估计其他题目的错误率。',16,'#526b7e')
    out.append('</svg>')
    Path('reports/branches.svg').write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':build()
