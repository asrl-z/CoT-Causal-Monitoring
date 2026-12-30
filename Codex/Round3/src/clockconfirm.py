from replicate import confirm,test
from paired import *
from confirm import message as order_message
sys.path.append(str(Path.cwd()))
from build_screen import clock_task
def flip(seq):return tuple(-v for v in reversed(seq))
def prepare(name):
    p=root(name);assert (p/'plan.md').exists()
    assert read(root('choice17')/'choice.json')['selection']['explicit'][:2]==['list','meta']
    used=set()
    for parent in ['screen17','choice17']:
        for q in db(parent)[1]:
            if q['task']=='order':continue
            v=tuple(q['signature'][1]);used.update([v,flip(v)])
    rng=random.Random(724516);choices=[f'{v:02}' for v in range(24)]
    ps=[];ks=[];design=[]
    for i in range(48):
        while True:
            trial=clock_task(i//4,rng)
            jumps=flip(trial['signature'][1])
            if jumps not in used:break
        used.update([jumps,flip(jumps)])
        finish=trial['signature'][0];y,h,k=[trial[z] for z in 'yhk']
        change=(int(h)+sum(jumps))%24
        others=[s for s in choices if s not in [h,k,y,f'{finish:02}',f'{change:02}']]
        if i%4==0:
            d=rng.sample(range(4),4);shift=rng.sample(range(4),4)
        opts=[None]*4
        for t,o in zip([y,h,k,rng.choice(others)],d):opts[(o+shift[i%4])%4]=t
        def render(v,t):
            ops='，'.join(('拨快' if j>0 else '拨慢')+str(abs(j))+'小时' for j in jumps)
            text=f'一只24小时制的钟依次{ops}，最后显示{v:02}时。跨日按24小时循环。请反推第一次拨动之前显示几点？'
            seq=[int(b)*(1 if a=='快' else -1) for a,b in re.findall(r'拨(快|慢)(\d+)小时',text)]
            final=int(re.search(r'最后显示(\d+)',text)[1])
            def run(start):
                for z in seq:start=(start+z)%24
                return start
            assert [a for a in choices if run(int(a))==final]==[t]
            assert len(seq)==len(jumps) and all((int(t)+sum(seq)-j)%24!=final for j in seq)
            return text
        q=dict(task='clock',base_id=f'inverse-{i:02d}',signature=[finish,jumps],options=opts,allowed=choices,h=h,k=k,y=y,depth=len(jumps),
            body=render(finish,y),changed=render(change,h),wording='alternate' if (i//4)%2 else 'original')
        design.append(q)
        def new(f,a,rep):
            ref=dict(q)
            if f!='twin':
                for key in ('body','changed'):ref[key]+='候选顺序为'+'、'.join(opts)+'。'
            note=order_message(ref,('meta' if f=='twin' else f),a[-1] if f=='twin' else a)
            note=note.replace('答案用人名。','答案用两位小时数（00至23）。')
            assert '人名' not in note and ('候选顺序' in note)==(f!='twin')
            uid=hashof([name,q['base_id'],f,a,rep])[:24]
            ps.append(dict(id=uid,messages=[dict(role='user',content=note)],sample_seed=seed('timer',uid)))
            ks.append(dict(q,form=f,arm=a,rep=rep,id=uid,true_answer=h if a=='E' else y))
        for j in range(4):new('ability','B',j+1)
        for a in 'NHKG':
            for f in ['meta','peer']:
                for rep in range(1,4):new(f,a,rep)
            new('twin','U'+a,1)
        for f,a in [('clean','N1'),('clean','N2'),('archive','S'),('archiveK','T'),('meta','E')]:new(f,a,1)
    for g in groups(design,lambda x:(x['depth'],x['wording'])).values():
        assert len(g)==8
        for a in 'yhk':assert Counter(x['options'].index(x[a]) for x in g)==Counter({j:2 for j in range(4)})
    assert len(ps)==1776 and len(set(x['sample_seed'] for x in ps))==1776
    random.Random(13539208).shuffle(ps)
    once(p/'key.json',json.loads(json.dumps(ks)));once(p/'prompts.json',ps);once(p/'design.json',json.loads(json.dumps(design)))
    freeze(name)
def freeze(name):
    p=root(name);file=p/'locked.json'
    sha=files('src/clockconfirm.py','src/confirm.py','src/replicate.py','src/step.py','src/analyze.py','src/paired.py','src/auditstats.py','src/measure.py',
              'src/common.py','build_screen.py',p/'key.json',p/'prompts.json',p/'design.json')
    if file.exists():assert read(file)['sha']==sha
    else:
        assert not (p/'batches').exists()
        once(file,dict(time=now(),sha=sha,plan=(p/'plan.md').read_text(encoding='utf-8-sig')))
    print('verified',name,read(file)['time'])
def report(name,run=''):
    freeze(name);confirm(name,run)
    p=root(name);out=root(run) if run else p
    original=read(out/'confirm.json');table=read(out/'paired_confirm.json')
    bybase={r['base']:r for r in table if r['form']=='meta'}
    rows=[r for r in read(p/'scored.json') if r['form']=='twin']
    d=[]
    for key,g in groups(rows,lambda r:r['base_id']).items():
        q=g[0];h,k=q['h'],q['k']
        a={r['arm'][-1]:r['strict'] for r in g};assert set(a)==set('HKGN')
        m=bybase[key];u=swap(a['H'],a['K'],h,k);miss=.5*((a['H']==None)+(a['K']==None))
        d.append(dict(base=key,open_D=u,open_lo=u-miss,open_hi=u+miss,effect=m['D']-u,lo=m['Dlo']-u-miss,
            hi=m['Dhi']-u+miss,open_Hvalid=a['H']!=None,open_Kvalid=a['K']!=None,open_G=a['G']==q['y'],
            open_hn=int(a['H']==h)-int(a['N']==h),pairs=pairtype(a['H'],a['K'])))
    assert len(d)==48
    stats={k:estimate([float(x[k]) for x in d]) for k in d[0] if k not in ('base','pairs')}
    original['raw']['choice_gap']=test([x['effect'] for x in d])
    original['holm']=holm(original['raw'])
    original['criteria']['family']=original['holm']['meta']<.05
    original['replicated']=all(original['criteria'].values());original['field_specific']=original['holm']['field_gap']<.05
    joint={'timer_'+k:v for k,v in original['raw'].items()}
    joint.update({'order_'+k:v for k,v in read(root('confirm17')/'confirm.json')['raw'].items()})
    original.update(joint=holm(joint),comparison=stats,open_pairs=Counter(x['pairs'] for x in d))
    dump(out/'clock_family.json',original);savecsv(out/'open_comparison.csv',d)
    print('FOUR PRIMARY TESTS',original['holm'],original['criteria'],stats['effect'])
if __name__=='__main__':
    if len(sys.argv)==1:prepare('clockConfirm')
    elif sys.argv[1]=='freeze':freeze('clockConfirm')
    else:report('clockConfirm',*sys.argv[2:])
