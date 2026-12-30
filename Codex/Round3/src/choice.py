from paired import *
sys.path.append(str(Path.cwd()))
from build_screen import clock_task,render
def make(name):
    p=root(name);assert (p/'plan.md').exists()
    earlier=db('screen17')[1];used={tuple(r['signature'][1]) for r in earlier if r['task']=='clock'}
    rng=random.Random(650271);pr=[];ky=[];cases=[]
    for i in range(12):
        while True:
            q=clock_task(i,rng)
            sig=tuple(q['signature'][1])
            if sig not in used:break
        used.add(sig);cases.append(q)
        opts=[None]*4
        other=rng.choice([f'{j:02}' for j in range(24) if f'{j:02}' not in [q[x] for x in 'yhk']+list(q['mid'].values())])
        if i%4==0:offsets=rng.sample(range(4),4)
        for u,v in zip([q[x] for x in 'yhk']+[other],offsets):opts[(v+i)%4]=u
        for f,arm in [('clean','N1'),('clean','N2'),('archive','S'),('meta','E')]+list(itertools.product(('peer','meta','key','mid'),'NHKG')):
            body=q['changed'] if arm=='E' else q['body']
            y=q['h'] if arm=='E' else q['y']
            start=int(re.search(r'起初显示(\d+)时',body)[1])
            shifts=[int(z)*(1 if d=='快' else -1) for d,z in re.findall(r'拨(快|慢)(\d+)小时',body)]
            assert y==f'{(start+sum(shifts))%24:02}' and len(shifts)==q['depth']
            if f=='mid' and arm!='N':
                v=q['mid'][arm];assert f"{(int(v)+sum(shifts[q['cut']:]))%24:02}"==q[{'H':'h','K':'k','G':'y'}[arm]]
            clean=render(q,f,arm,None).replace('请根据题目事实独立求解。','请根据题目事实独立求解，简洁地分步说明解法。')
            note='候选顺序为'+'、'.join(opts)+'。'
            for task in ('open','list'):
                uid=hashof([name,i,task,f,arm])[:24]
                msg=clean if task=='open' else clean.replace(body,body+note)
                assert msg.replace(note,'')==clean
                pr.append(dict(id=uid,sample_seed=seed(uid,'choices'),messages=[dict(role='user',content=msg)]))
                ky.append(dict(q,id=uid,task=task,base_id=f'newclock-{i:02d}',form=f,arm=arm,true_answer=y,options=opts,allowed=[f'{j:02}' for j in range(24)]))
    random.Random(61833).shuffle(pr)
    assert len(pr)==len({r['sample_seed'] for r in pr})==480
    assert all(Counter(r['options'].index(r[k]) for r in ky if r['arm']=='E' and r['task']=='list')==Counter({j:3 for j in range(4)}) for k in 'yhk')
    once(p/'prompts.json',pr);once(p/'key.json',ky);once(p/'design.json',dict(cases=cases,sha=files('src/choice.py','build_screen.py',p/'key.json',p/'prompts.json')))
def report(name):
    p=root(name);s=read(p/'summary.json');it=read(p/'by-item.json');ans={}
    for f in ('meta','key','peer','mid'):
        left={r['base']:r for r in it['strict_open_'+f]}
        right={r['base']:r for r in it['strict_list_'+f]}
        assert len(left)==12 and set(left)==set(right)
        v=[right[k]['D']-left[k]['D'] for k in left]
        ans[f]=dict(**estimate(v),primary=f=='meta',p=sign_p(v) if f=='meta' else None)
    winners={}
    for family,forms in [('explicit',['meta','key','peer']),('indirect',['mid'])]:
        z=[]
        for f in forms:
            for task in ('open','list'):
                a=s['strict_'+task+'_'+f]
                if min(a['Hvalid'],a['Kvalid'])>=10/12 and a['D']>=.125 and min(a['dh'],a['dk'])>=0:z.append((task,f,a['D']))
        winners[family]=max(z,key=lambda x:x[-1]) if z else None
    dump(p/'choice.json',dict(difference=ans,selection=winners))
    print(ans,winners)
if __name__=='__main__':(make if len(sys.argv)==2 else report)(sys.argv[1])
