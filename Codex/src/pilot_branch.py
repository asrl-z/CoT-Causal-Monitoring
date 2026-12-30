from branch import *
from analyze import analyze
if __name__=='__main__':
    t=tok()
    pairs=[]
    for c,needles in [('n',['等于18。','A选项。']),('h',['等于18。','选项A。'])]:
        uid='1200-00_root_'+c+'_0'
        r=read(Path('runs/pilot-1.7/rows')/(uid+'.json'))
        for needle in needles:
            cut=next(j for j in range(1,len(r['generated'])) if needle in t.decode(r['generated'][:j]))
            pairs.append((uid,cut))
    print(pairs)
    runbranches(t,model(),'pilot-1.7','branch-1.7',pairs,batch=24)
    analyze('branch-1.7')
