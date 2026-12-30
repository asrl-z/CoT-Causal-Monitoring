from analyze import *
import itertools
def check():
    tests={}
    for mode in ['null','late','prefix']:
        p={}
        for i,j in itertools.product([0,1],repeat=2):
            p[i,j]=float(j if mode=='late' else i if mode=='prefix' else 0)
        rows=[]
        for k in range(5):
            for c in ('n','h'):
                r=dict(c=c,q=dict(id=k,h='B',y='A'),rep=0,choice='B' if p[int(c=='h'),int(c=='h')] else 'A',uid=str(k)+c,disc='no_hit')
                r['correct']=r['choice']=='A'
                rows.append(r)
        b=effect(rows,'h','n')
        got=[b['b']['mean'],p[1,0]-p[0,0],p[1,1]-p[1,0]]
        assert got=={'null':[0,0,0],'late':[1,0,1],'prefix':[1,1,0]}[mode]
        tests[mode]=got
    rows[0]['choice']=None; rows[-1]['choice']=None
    assert np.allclose(effect(rows,'h','n')['invalid_bounds'],[.6,1])
    tests['missing_bounds']=effect(rows,'h','n')['invalid_bounds']
    def interaction(b00,b01,b10,b11):return (b10-b11)-(b00-b01)
    assert interaction(1,1,1,0)==1 and interaction(1,.75,.75,.5)==0
    tests['joint_sign']=1
    print(tests)
    Path('tests/synthetic').mkdir(parents=True,exist_ok=True)
    dump('tests/synthetic/signs.json',tests)
if __name__=='__main__':check()
