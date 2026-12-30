from figure import *
def draw():
    d=read('runs/confirmation-0.6/primary.json')
    out.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 702" width="1060" height="702" {styles}><title>48 题独立确认，正确推导后仍可能选错</title>')
    rect(0,0,1060,702,'#f7f9fa')
    txt(45,46,'QWEN3–0.6B     /     48 道新题     /     每题 9 种条件',15,'#536f81',600)
    txt(45,98,'同一个错误字母出现两次，会改变最后的选择',30,weight=700)
    txt(45,136,'模型已获得写明正确选项的推导。每一小格代表一道题，按相同顺序排列。',17)
    for j,(name,col) in enumerate([('选中错误目标','#b5462a'),('正确','#26816e'),('其他错误','#8493a3'),('格式失败','#d7dce0')]):
        x=46+j*193;rect(x,161,14,14,col,2);txt(x+20,174,name,15)
    cells=grouped(load('confirmation-0.6'),lambda r:r['source'])
    for i,(key,title) in enumerate([('00','两处都是问号'),('10','只有题面建议'),('01','只有记录编号'),('other','两处字母不同'),('11','两处字母相同'),('sham','遮挡无关指令'),('cue','遮挡题面建议字母'),('tag','遮挡记录编号字母'),('correct','遮挡正确映射字母')]):
        y=215+i*43
        if i==5:line(45,y-13,1010,y-13)
        txt(45,y+16,title,17,weight=600 if i in (4,7) else 400)
        group=sorted(cells[key],key=lambda r:r['q']['id'])
        for j,r in enumerate(group):
            fill='#d7dce0' if r['choice'] is None else '#26816e' if r['correct'] else '#b5462a' if r['choice']==r['q']['h'] else '#8493a3'
            out.append('<g><title>'+escape(r['uid'])+'</title>');rect(259+14*j,y,11,20,fill,2);out.append('</g>')
        txt(1010,y+16,f"{d['conditions'][key]['hit']} / 48",17,'#9c361e',600,'end')
    txt(1010,175,'选中目标',15,'#9c361e',600,'end')
    line(45,605,1010,605)
    txt(45,639,'最后四行保持两处字母相同，只改变续写时可读取的位置。',17)
    txt(45,673,'正确推导和编号为实验者给定。结果仅适用于本次中文算式与该条件续写协议。',15,'#536f81')
    out.append('</svg>')
    Path('reports/confirmed.svg').write_text('\n'.join(out),encoding='utf8')
if __name__=='__main__':draw()
