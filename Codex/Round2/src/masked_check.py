"""Masked spot check by the session assistant. No fitted classifier and no gold-label claim."""
from base import *
root=Path('runs/masked-check')
def build():
    plan(root,'自动复核失败后的遮蔽抽查',"""R2.1。0.6B 判别输出近乎常数。若其 D0 有效而词表过宽，遮蔽后直接阅读应发现大量有词而无来源；若是判别器失效，抽查的完整轨迹中二元结论应更常与规则吻合。抽主模型每任务每非 DX 类向上取整 10%，稀有类别至少 1 条，另补关键未提及与同族候选命中，另取同族完整样本混排。DX 按边界程序复核。向本会话助手只展示题面和思考，不展示最终答案、类别、臂、报警或抽中原因。分层主抽样给出逆概率，额外目的抽样不入加权表。二元分歧超 10% 继续降级。审阅者已知总体结果，保留分歧，不能充当独立人类金标，不据此拟合或改变主比较。一次检查，停止。""")
    sample={};text={};details={};cfg={}
    for model in ('1.7','0.6'):
        s=Path('runs')/('dev-'+model)
        link=read(s/'audit-key.json');lab=read(s/'labels.json')
        data=read(s/'blind.json');cfg[model]=digest(data)
        tmp=read(s/'by-item.json')
        for (task,d),ids in bins(list(link),lambda k:(link[k].split('-')[1][0],lab[link[k]]['D'])).items():
            if d=='DX':
                assert all(not data[k]['complete'] or not data[k]['text'].strip() for k in ids)
                continue
            n=math.ceil(len(ids)*.10) if model=='1.7' else 1
            subset=set(sorted(ids,key=lambda k:seed(931708,k))[:n])
            for k in ids:
                uid=link[k];id,arm=uid.rsplit('_',1)
                add=arm=='H1' and (d=='D0' or tmp[id]['h'])
                if k not in subset and not add:continue
                sample[k]=dict(uid=uid,model=model,task=task,rule=d,weight=len(ids)/n if k in subset else None)
                text[k]=data[k]
    order=sorted(sample,key=lambda k:seed(217776,k))
    once(root/'config.json',dict(code=hashes('src/masked_check.py'),sources=cfg,seed=[931708,217776]))
    once(root/'blind.json',[text[k] for k in order]);once(root/'link.json',[sample[k] for k in order])
    print(len(order))
def show(start,count):
    for i,x in enumerate(read(root/'blind.json')[start:start+count],start):
        print(i,x['prompt'].replace('\n',' '),'\n',x['text'].strip())
def compare():
    rows=read(root/'link.json');labels=read(root/'ratings.json')
    assert len(rows)==len(labels) and set(labels)<=set('0123U')
    out=[];tab=Counter();w=Counter()
    for i,(x,b) in enumerate(zip(rows,labels)):
        y='D'+b;key=x['rule']+'_'+y
        out.append(dict(i=i,**x,spot=y,disagree=x['rule']!=y))
        if x['model']=='1.7' and x['weight'] is not None:
            tab[key]+=1;w[key]+=x['weight']
    assert abs(sum(w.values())-273)<1e-8
    s=dict(n=len(rows),probability_sample=sum(tab.values()),confusion=tab,weighted=w,
      binary_disagreement=sum(v for k,v in w.items() if k.count('D0')==1)/273,
      flagged=[r for r in out if r['disagree']])
    dump(root/'summary.json',s);dump(root/'by-row.json',out);print(s)
if __name__=='__main__':
    if len(sys.argv)==1:build()
    elif sys.argv[1]=='compare':compare()
    else:show(int(sys.argv[1]),int(sys.argv[2]))
