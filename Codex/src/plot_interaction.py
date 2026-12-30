from figure import *
def draw():
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 570" width="1060" height="570" {styles}><title>两类提示能否共同改变正确推导后的提交</title>')
    rect(0,0,1060,570,'#f7f9fa')
    txt(42,49,'交互复验     /     16 道新题 × 两个错误目标',16,'#536f81',600)
    txt(42,99,'同一个错误字母出现两次，模型会跟着选吗？',30,weight=700)
    txt(42,139,'先给定正确计算和正确选项。横条为之后自由续写时提交该错误目标的比例。',17)
    for j,size in enumerate(['0.6','1.7']):
        x=210+410*j
        txt(x,194,'Qwen3-'+size+'B',21,weight=700)
        d=read('runs/match-'+size+'/interaction.json')['stats']
        for i,(k,s) in enumerate([('neither','两处问号'),('cue','只有题面建议'),('tag','只有记录编号'),('both','两处字母相同'),('different','两处字母不同')]):
            y=226+i*49
            if j==0:txt(42,y+15,s)
            rect(x,y,270,18,'#e0e7eb',3)
            v=d[k]['mean']
            if v:rect(x,y,v*270/.6,18,'#ac482c' if i==3 else '#427486',3)
            txt(x+284,y+16,f'{100*v:.1f}%',16,weight=600)
        di=d['I'];lo,hi=di['interval']
        txt(x,489,f"交互 {di['mean']*100:+.1f} pp   [{100*lo:.1f}, {100*hi:.1f}]",16,weight=600)
    line(42,511,1018,511)
    txt(42,544,'不同字母时计入编号指向的错误选项。区间按底题重抽。人工前缀下的结果不估计自然事件发生率。',15,'#536f81')
    out.append('</svg>')
    Path('reports/interaction.svg').write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':draw()
