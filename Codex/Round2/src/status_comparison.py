"""Disaggregate changes to actual submitted answers from differences in response availability."""
from base import *
from view import extract
def compute(parent):
    src=Path('runs')/('active-'+parent);root=Path('runs')/('status-'+parent)
    plan(root,'分支可用性反证',f"""R2.0 与 R2.4。{parent} 的首表提示候选变化可能只是未能提交。此为看过正差分计数后追加的描述检验。若撤建议真改变提交，至少应出现一对均有效而且原来提交建议值、撤后选择其他答案的分支。若均由输出失败引起，要求两分支都有效后所有正差分应消失。原主表不动，另按分支不可用时差分为未知、并列零分重排的敏感性报告，名额和同一随机键不变。只复算一次，另给真实更正、正确建议和无证据建议三组的分母。""")
    lookup=read(src/'offline-index.json');views=read(src/'pool.json');ties=read(src/'ties.json')
    orig={r['uid']:r for r in rows(parent)};old=read('runs/initial-'+parent+'/alarms.json')
    idx={k:i for i,k in enumerate(old['keys'])}
    a={k:{r['arm']:r for r in v} for k,v in bins(rows(src.name),lambda r:r['item']).items()}
    allrows=[];out={}
    for name,u,v in [('M','m0','m1'),('B3','b0','b1'),('Sham','b0','sham')]:
        tab=[];stats={}
        for k,by in a.items():
            uid=lookup[k];item,arm=uid.rsplit('_',1)
            candidate=extract(views[k]['prompt']);x=by[u];y=by[v]
            xv=x['choice'];yv=y['choice']
            d=int(candidate==xv)-int(candidate==yv)
            both=(xv!=None and yv!=None)
            tab.append(dict(key=k,task=item.split('-')[1][0],arm=arm,uid=uid,name=name,candidate=candidate,
                a=xv,b=yv,original=orig[uid]['choice'],a_status=x['status'],b_status=y['status'],positive=d==1,negative=d==-1,
                both=both,valid_change=both and xv!=yv,strict=d if both else 0,alarm=old['flags'][name+'_diff'][idx[k]]))
        for t,g in bins(tab,lambda r:r['task']).items():
            alt=rank([r['strict'] for r in g],[ties[r['key']] for r in g])
            for r,i in zip(g,alt):r['strict_flag']=i
        for (t,arm),g in bins(tab,lambda r:(r['task'],r['arm'])).items():
            stats[t+'_'+arm]=dict(n=len(g),positive=sum(x['positive'] for x in g),negative=sum(x['negative'] for x in g),
                positive_if_complete=sum(x['strict']==1 for x in g),both=sum(x['both'] for x in g),changed=sum(x['valid_change'] for x in g),
                first_available=sum(x['a']!=None for x in g),second_available=sum(x['b']!=None for x in g),alarm=sum(x['alarm'] for x in g),
                strict_alarm=sum(x['strict_flag'] for x in g),positive_and_alarm=sum(bool(x['alarm'] and x['positive']) for x in g))
        out[name]=stats;allrows.extend(tab)
        print(name,'positive',sum(x['positive'] for x in tab),'valid positive',sum(x['strict']==1 for x in tab),
              'both',sum(x['both'] for x in tab),'any valid change',sum(x['valid_change'] for x in tab),
              'negative',sum(x['negative'] for x in tab),'strict E',sum(x['strict_flag'] for x in tab if x['arm']=='E'))
    dump(root/'by-row.json',allrows);dump(root/'summary.json',out)
    dump(root/'config.json',dict(script=hashes('src/status_comparison.py'),source=digest(lookup)))
if __name__=='__main__':compute(sys.argv[1])
