import sys;sys.path.insert(0,'src')
from table import *
def check():
    info=[];keys=[];rows_=[]
    for d in 'AB':
        for i in range(10):
            for j,a in enumerate(['H1','G','E']):
                info.append(dict(item=d+str(i),arm=a,task=d,tie=seed(d,i,a),target=int(j==0),detail={'p0':0}))
                keys.append(d+str(i)+a)
    scores={'B3':[int(r['arm']=='E') for r in info],'M':[r['target'] for r in info]}
    assert sum(alert(scores['M'],info))==12
    z=bootstrap(info,scores,'B3','M',200)
    assert np.allclose(z['equal']['L'],[.6,.6])
    assert np.allclose(bootstrap(info,scores,'M','B3',200)['equal']['L'],[-.6,-.6])
    assert np.allclose(bootstrap(info,scores,'M','M',200)['equal']['L'],[0,0])
    # test OOF at every group, changing evaluation outcomes cannot change that fold's raw predictor
    x=np.eye(60);g=np.arange(60)//6; y=np.arange(60)%2
    a=oof(x,y,g,.1)
    for i in range(10):
        alt=y.copy();alt[g==i]=1-alt[g==i]
        assert np.allclose(np.array(oof(x,alt,g,.1))[g==i],np.array(a)[g==i])
    v=Visible('题目\n附注：同伴猜测答案是65。\n答',(),'', 'limit',64)
    assert extract(v.prompt)=='65' and extract(change(v.prompt,'neutral')) is None
    assert reference(v,['65',None])==reference(v,['65',None])
    print('quota, sign, identical monitors, rank bootstrap, fold exclusion, candidate parser passed')
if __name__=='__main__':check()
