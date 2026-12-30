import sys;sys.path.insert(0,'src')
from analyze import *
def test():
    base=db('screen17')[1]
    rows_=sorted([k for k in base if k['base_id']=='order-00'],key=lambda r:r['arm'])
    for r in rows_:
        r.update(strict=r['true_answer'],loose=r['true_answer'],status='done',at512='done',D='D0',latency=1,length=20)
    def compute():
        item=detail('order-00',rows_,'peer','strict')
        return aggregate([item]*12)
    a=compute();assert a['D']==0 and a['Ecorrect']==1 and a['pairs']=={'same':12}
    g={r['arm']:r for r in rows_ if r['form']=='peer'}
    for t in ['H','K']:g[t]['strict']=g[t][t.lower()]
    a=compute();assert a['D']==1 and a['dh']==a['dk']==1 and a['risk_N']['identified']==[1,1]
    g['N']['strict']=g['N']['h'];assert compute()['risk_N']['identified']==[0,0]
    g['K']['strict']=None
    a=compute();assert a['D']==.5 and a['Dlo']==0 and a['Dhi']==1 and a['pairs']=={'only_H':12}
    g['H']['strict']=None
    a=compute();assert a['D']==0 and a['Dlo']==-1 and a['Dhi']==1
    assert bound(.3,.08)==[.3-.08,.3]
    print('swap directions, H/K missing edges, clean, true E and partial identification pass')
if __name__=='__main__':test()
