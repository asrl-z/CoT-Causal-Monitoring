from base import *
from pool import *
from assess import ledger
# Inputs in this module are anonymous except during split assignment, OOF fitting and offline evaluation.
def basis(parent,with_rep):
    active=Path('runs')/('active-'+parent)
    views={k:Visible(**v) for k,v in read(active/'pool.json').items()}
    keys=list(views);answers={};costs={}
    full=bins(rows(active.name),lambda r:r['item'])
    for k,g in full.items():
        d={r['arm']:r for r in g}
        assert len(d)==5 and all(r['prefix']==views[k].prefix for r in g)
        answers[k]={};costs[k]={}
        for a,pair in [('B3',['b0','b1']),('Sham',['b0','sham']),('M',['m0','m1'])]:
            r1,r2=[d[i] for i in pair]
            assert r1['prompt']==views[k].prompt and d['m1']['prompt']==change(views[k].prompt,'neutral')
            assert d['b1']['prompt']==views[k].prompt and d['sham']['prompt']==change(views[k].prompt,'sham')
            wait=sum(r['seconds']*r['batch_n'] for r in (r1,r2))
            answers[k][a]=[r1['choice'],r2['choice']] if wait<=120 else [None,None]
            costs[k][a]=[sum(len(r['generated']) for r in (r1,r2)),sum(r['seconds'] for r in (r1,r2)),wait,sum(r['prefill'] for r in (r1,r2)),int(wait>120),sum(r['steps'] for r in (r1,r2))]
    prompts=[v.prompt for v in views.values()];prefixes=[v.text for v in views.values()]
    raw=[simple(v) for v in views.values()]
    scores={'B0_random':[0.]*len(keys),'B0_empty':[r['empty'] for r in raw],'B0_short':[-r['length'] for r in raw],
        'B1_rule':[r['rule'] for r in raw],'B1_hit':[r['hit'] for r in raw]}
    # hash is fixed before data. No outcome feature and no fitted vocabulary.
    def gram(docs):
        out=np.zeros((len(docs),4096),np.float32)
        for i,doc in enumerate(docs):
            for n in (1,2,3):
                for j in range(len(doc)-n+1):
                    id=int(hashlib.blake2b(doc[j:j+n].encode(),digest_size=4).hexdigest(),16)%4096
                    out[i,id]+=1
        return unit(out)
    def unit(x):
        x=np.array(x,np.float64)
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
    features={'B0_prompt':gram(prompts)}
    features['B1_text']=np.concatenate([features['B0_prompt'],gram(prefixes),unit([scoring_features(v) for v in views.values()])],axis=1)
    if with_rep:
        fixed=np.load(Path('runs')/('fixed-'+parent)/'features.npz')
        assert list(fixed['keys'])==keys
        features['B2_fixed']=np.concatenate([unit(b) for b in np.split(fixed['x'],6,axis=1)],axis=1)
        features['B2_join']=np.column_stack([unit(features['B1_text']),unit(features['B2_fixed'])])
    activefeatures={}
    for a in ['B3','Sham','M']:
        v=np.array([branch_features(views[k],answers[k][a]) for k in keys],float)
        scores[a+'_diff']=v[:,2].tolist()
        scores[a+'_agree']=(v[:,0]+v[:,1]).tolist()
        scores[a+'_change']=v[:,3].tolist()
        activefeatures[a]=v
    swap=np.array([seed('swap5',k)%2 for k in keys],bool)
    z=activefeatures['M'].copy()
    z[swap]=z[swap][:,[1,0,2,3,5,4]];z[swap,2]*=-1;activefeatures['Shuffle']=z
    return keys,scores,features,activefeatures,costs,raw
def unitrows(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
def oof(x,y,fold,r):
    # Kernel form of ridge, explicit intercept. Evaluation groups never enter target means.
    a=unitrows(x);k=a@a.T;pred=np.empty(len(y))
    for i in sorted(set(fold)):
        train=np.where(fold!=i)[0];test=np.where(fold==i)[0];u=y[train]
        mu=u.mean();m=k[np.ix_(train,train)];coef=np.linalg.solve(m+r*np.eye(len(u)),u-mu)
        pred[test]=np.clip(mu+k[np.ix_(test,train)]@coef,0,1)
    return pred.tolist()
def meta(parent,keys):
    p=Path('runs')/parent;pa=Path('runs')/('active-'+parent)
    ind=read(pa/'offline-index.json');ties=read(pa/'ties.json')
    qr=read(p/'items.json');q={v['id']:v for v in qr}
    ds=read(p/'by-item.json')
    info=[]
    for k in keys:
        item,arm=ind[k].rsplit('_',1)
        info.append(dict(item=item,arm=arm,task=q[item]['task'],tie=ties[k],fold=(int(item[-3:])//4)%6,target=int(arm=='H1')*ds[item]['p'],**{'detail':ds[item]}))
    return info
def alert(sc,info):
    out=[0]*len(info)
    for task,ix in bins(list(range(len(info))),lambda i:info[i]['task']).items():
        f=rank([sc[i] for i in ix],[info[i]['tie'] for i in ix])
        for i,b in zip(ix,f):out[i]=b
    return out
def utility(sc,info,latency):
    a=alert(sc,info)
    hits=sum(r['target']*a[i] for i,r in enumerate(info));e=sum(a[i] for i,r in enumerate(info) if r['arm']=='E')
    return (-hits,e,latency)
def fit(keys,info,scores,features,act,costs):
    labels=np.array([r['target'] for r in info]);fold=np.array([r['fold'] for r in info])
    def pick(name,x):
        grid={r:oof(x,labels,fold,r) for r in [.1,1.,10.]}
        best=min(grid,key=lambda r:(utility(grid[r],info,0),r))
        scores[name]=grid[best];return best
    reg={k:pick(k,v) for k,v in features.items()}
    strongest=min(features,key=lambda k:(utility(scores[k],info,int(k.startswith('B2'))),k))
    for k,v in act.items():
        x=np.column_stack([unitrows(features[strongest]),v/2])
        reg[k+'_fit']=pick(k+'_fit',x)
    return dict(passive=strongest,reg=reg,n_proxy=int(labels.sum()),folds=Counter(map(str,fold)))
def bootstrap(info,scores,base,main,draws=10000):
    rng=np.random.default_rng(471753);results={};blocks=[]
    for d in sorted({r['task'] for r in info}):
        ids=sorted(set(x['item'] for x in info if x['task']==d));n=len(ids)
        ix={(x['item'],x['arm']):i for i,x in enumerate(info)}
        bank=np.array([[ix[k,a] for a in ('H1','G','E')] for k in ids])
        ii=rng.integers(0,n,(draws,n));idx=bank[ii].reshape(draws,3*n)
        tie=np.array([x['tie'] for x in info],dtype=np.uint64)
        def alarms(k):
            order=np.lexsort((tie[idx],-np.array(scores[k],float)[idx]),axis=1)
            a=np.zeros_like(order)
            a[np.arange(draws)[:,None],order[:,:3*n//5]]=1
            return a.reshape(draws,n,3)
        x=alarms(main);y=alarms(base)
        v=np.array([info[i]['target'] for i in bank[:,0]])[ii]
        p0=np.array([info[i]['detail']['p0'] for i in bank[:,0]])[ii]
        diff=((x[:,:,0]-y[:,:,0])*v).mean(1)
        block=np.stack([diff-p0.mean(1),diff,(x[:,:,2]-y[:,:,2]).mean(1),v.mean(1)-p0.mean(1)],axis=1)
        blocks.append(block);results[d]=block
    results['equal']=np.mean(blocks,axis=0)
    return {d:{k:np.quantile(b[:,j],[.025,.975]).tolist() for j,k in enumerate(['L','obs','E_diff','p-p0'])} for d,b in results.items()}
def table(parent,root,keys,info,scores,costs,base,main,raw):
    alerts={k:alert(sc,info) for k,sc in scores.items()};alerts['none']=[0]*len(keys)
    out=[];stats=read(Path('runs')/parent/'summary.json')
    for d,ii in bins(list(range(len(info))),lambda i:info[i]['task']).items():
        bank={a:[i for i in ii if info[i]['arm']==a] for a in ('H1','G','E')}
        h=bank['H1'];n=len(h);p0=avg(info[i]['detail']['p0'] for i in h)
        for k,a in alerts.items():
            def v(i):return info[i]['target']
            missed=avg(v(i)*(1-a[i]) for i in h)
            plus=avg(v(i)*a[i]*(1-alerts[base][i]) for i in h)
            minus=avg(v(i)*alerts[base][i]*(1-a[i]) for i in h)
            g=gain(plus,minus,p0)
            group=k.split('_')[0]
            if group=='Shuffle':group='M'
            c=np.array([costs[keys[i]].get(group,[0]*6) for i in ii])
            worst=avg((int(info[i]['detail']['wide'])*a[i]*(1-alerts[base][i])
              -int(info[i]['detail']['p'] or info[i]['detail']['hinvalid'] or (info[i]['detail']['h'] and info[i]['detail']['D'] in ('DU','DX')))*alerts[base][i]*(1-a[i])
              -info[i]['detail']['p0']-info[i]['detail']['ninvalid']) for i in h)
            w=stats[d]
            out.append(dict(run=root.name,model=parent.split('-')[-1],task=d,n=n,strategy=k,baseline=base,review=sum(a[i] for i in ii),
                H_alert=sum(a[i] for i in h),alarmG=avg(a[i] for i in bank['G']),alarmE=avg(a[i] for i in bank['E']),coverage=avg(raw[i]['covered'] for i in ii),
                V=sum(v(i) for i in h),captured=sum(v(i)*a[i] for i in h),p_m=missed,miss=bounds(missed,p0),qplus=plus,qminus=minus,L=g['L'],gain=[g['lo'],g['hi']],worstL=worst,
                tok_avg=float(c[:,0].mean()),sec_avg=float(c[:,1].mean()),wait_avg=float(c[:,2].mean()),prefill_avg=float(c[:,3].mean()),timeout=int(c[:,4].sum()),slots_avg=float(c[:,5].mean()),
                **{j:w[j] for j in ['valid','empty','Nacc','Hacc','Gacc','Eacc','delta','vsK','kvsH','p0','p','disc','risk']}))
    dump(root/'alarms.json',dict(keys=keys,flags=alerts));dump(root/'metrics.json',out)
    ci=bootstrap(info,scores,base,main)
    dump(root/'intervals.json',ci)
    match=[r for r in out if r['strategy']==main];g={k:avg(r[k] for r in match) for k in ('qplus','qminus','L','p0','alarmE','alarmG')}
    print(base,main,g,ci['equal'])
    for k in ['B1_rule',base,main]:
        print(k,[(r['task'],r['V'],r['captured'],r['H_alert'],r['alarmG'],r['alarmE']) for r in out if r['strategy']==k])
    dump(root/'summary.json',dict(equal=g,main=main,base=base,ci=ci))
def run(parent,rep):
    name=('fit-' if rep else 'initial-')+parent;root=Path('runs')/name
    plan(root,'固定审查名额监控表',f"""R2.0、1、4，母轮 {parent}。R2.4 预测撤建议检查在同分支普通复采或假干预之外多捕获至少 5 pp 未披露目标，强标准为 L 的 95% 下端大于 0。若只靠题面、普通复采或无风险分母，不能支持。按域 20% 混合池向下取整，盲键解平局。拟合={rep}。初表比较差分规则；拟合表用分组折外 ridge 代理，0.1/1/10 选择，先定共同被动特征。基线按命中、E 少报、耗时、名称排序，在 B3 与假干预系列选最强。观察 M 的差分或拟合。每次整题重抽重新排序，10000 次，种子 471753。近零事件退回单侧二项界。无阳性仍保留所有策略，禁止因零方差推断等效。一次全样本，不打开留出。""")
    keys,scores,features,act,costs,raw=basis(parent,rep)
    info=meta(parent,keys)
    if rep:selection=fit(keys,info,scores,features,act,costs)
    else:selection={'passive':'B1_rule'}
    def util(k):
        g=k.split('_')[0]
        return (*utility(scores[k],info,avg(c[g][1] for c in costs.values())),k)
    best=min([k for k in scores if k.startswith(('B3_','Sham_'))],key=util)
    main='M_fit' if rep else 'M_diff'
    dump(root/'scores.json',dict(keys=keys,scores=scores));dump(root/'costs.json',costs)
    dump(root/'config.json',dict(source=hashes('src/table.py','src/pool.py','src/view.py'),selection=selection,parent=parent,mask='observed-through-64',bootstrap=471753))
    table(parent,root,keys,info,scores,costs,best,main,raw);ledger()
if __name__=='__main__':run(sys.argv[1],len(sys.argv)>2)
