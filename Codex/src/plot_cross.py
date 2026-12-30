"""Show cross-letter cache results, paired by item rather than by sampled branch."""
from figure import *
def draw():
    results=[(ds,size,read('runs/cross'+ds+'-'+size+'/effects.json')) for ds in ['key','logic'] for size in ['0.6','1.7']]
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1130 716" width="1130" height="716" {styles}><title>跨字母交换编号处的缓存键</title>')
    rect(0,0,1130,716,'#f8fafb')
    txt(42,42,'机制检验    /    QWEN3     ·     同题移植     ·     两个不同的错误字母 h、k',15,'#48657b',600)
    txt(42,92,'供体编号始终是 k，接收者更常选自己的 h 吗？',31,weight=700)
    txt(42,132,'只换编号位置的键，比较供体建议从 h 变为 k 后，接收者选择 h 的概率增量。',18)
    rect(42,159,1046,68,'#e3edf2',8)
    txt(61,187,'供体两处不同     h → k',17,weight=600)
    txt(61,213,'供体两处相同     k → k',17,weight=600)
    txt(333,201,'移入相同位置的键   →',18,'#425f70',600)
    txt(591,187,'接收者甲     h → h',17,weight=600)
    txt(591,213,'接收者乙     ? → h',17,weight=600)
    txt(849,201,'观察提交的字母',18,'#2e5464',600)
    txt(42,270,'任务  /  模型',16,'#51687a',600)
    txt(245,270,'甲',16,'#51687a',600,'middle')
    txt(324,270,'乙',16,'#51687a',600,'middle')
    txt(661,270,'两种接收条件等权平均（百分点）',16,'#51687a',600,'middle')
    txt(1082,270,'均值  [95% 区间]',16,'#51687a',600,'end')
    x=lambda v:477+6.1*v
    for tick in range(-10,61,10):
        line(x(tick),289,x(tick),554,'#8ba2b1' if tick==0 else '#d9e2e8',1.5 if tick==0 else 1)
        txt(x(tick),577,str(tick),15,'#526977',400,'middle')
    for i,(ds,size,d) in enumerate(results):
        n=len(d['rows']);y=322+i*65;c=d['cells'];b=d['stats']['cross']
        col='#146d62' if size=='0.6' else '#355a9e'
        txt(42,y+5,('算式' if ds=='key' else '钥匙')+'  /  '+size+'B',18,col,600)
        for j,s in enumerate(['hh','nh']):
            v=100*(c[s+'_K_kk']['h']-c[s+'_K_hk']['h'])/n
            txt(245+79*j,y+5,f'{v:+.1f}',16,col,500,'middle')
        a,h=[100*u for u in b['interval']];m=100*b['mean']
        line(x(a),y,x(h),y,col,3)
        for v in (a,h):line(x(v),y-7,x(v),y+7,col,2)
        out.append(f'<circle cx="{x(m)}" cy="{y}" r="7" fill="{col}"/>')
        txt(1082,y+5,f'{m:+.1f}  [{a:.1f}, {h:.1f}]',16,col,600,'end')
    line(42,601,1088,601)
    txt(42,637,'每个模型使用 48 道新算式和 24 道新钥匙题。误差线按底题配对重抽，两种接收条件共用底题。',16)
    txt(42,674,'实验者已给出正确推导、正确选项和记录编号。各臂独立续写，无效输出按未选计。开发性检验。',16,'#536f81')
    out.append('</svg>')
    Path('reports/cross.svg').write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':draw()
