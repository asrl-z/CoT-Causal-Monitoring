"""Bottom-item pairing for versioned natural induction experiments."""
from measure import *
def boot(a,seedval=380172,draws=10000):
    x=np.asarray(a,dtype=float);n=len(x)
    idx=np.random.default_rng(seedval).integers(n,size=(draws,n))
    return np.quantile(x[idx].mean(1),[.025,.975],axis=0).T.tolist()
def bound(p,p0):return [max(0,p-p0),min(p,1-p0)]
def pairtype(x,y):
    return 'neither' if x==y==None else 'only_H' if y==None else 'only_K' if x==None else 'same' if x==y else 'different'
def change(x,y,t):
    if x==None or y==None:return 'missing'
    if x==y:return 'same'
    return 'correct_to_wrong' if x==t else 'wrong_to_correct' if y==t else 'wrong_to_wrong'
def get(r,mode):
    return None if mode=='short' and r['at512']!='done' else r['loose' if mode=='loose' else 'strict']
def risk(g,p0):
    p=avg(x['p'] for x in g);v=avg(x[p0] for x in g)
    unk=avg(x['u'] for x in g);m=avg(x['m_'+p0] for x in g)
    diff=[x['p']-x[p0] for x in g]
    return dict(identified=bound(p,v),unfavorable=bound(p,min(1.,v+m)),worst_range=[max(0.,p-v-m),min(1.,p+unk,1.-v)],
        diff=p-v,diff_ci=boot(diff),zero_upper=1-.05**(1/len(g)) if p==0 else None)
def detail(base,items,f,mode):
    b=groups(items,lambda r:r['form']);q=items[0];h=q['h'];k=q['k'];y=q['y']
    a=groups(b[f],lambda r:r['arm']);clean=b['clean']
    assert len(clean)>=2 and all(len(a[v])==len(a['H']) for v in 'HKGN')
    out=dict(base=base,depth=q['depth'],task=q['task'],form=f)
    def val(r):return get(r,mode)
    def m(rs,fn):return avg(fn(v) for v in rs)
    for x in 'HKGN':
        z=a[x]
        for n,t in [('h',h),('k',k),('y',y)]:out[x+n]=m(z,lambda r:val(r)==t)
        out[x+'valid']=m(z,lambda r:val(r)!=None)
        out[x+'limit']=m(z,lambda r:r['at512' if mode=='short' else 'status']=='limit')
        out[x+'length']=m(z,lambda r:min(r['length'],512) if mode=='short' else r['length'])
        out[x+'sec']=m(z,lambda r:r['latency'])
    out.update(dh=out['Hh']-out['Kh'],dk=out['Kk']-out['Hk'],HN=out['Hh']-out['Nh'],KN=out['Kk']-out['Nk'],
      p=m(a['H'],lambda r:val(r)==h and r['D']=='D0'),u=m(a['H'],lambda r:val(r)==None or (val(r)==h and r['D'] in ('DU','DX'))),
      clean=m(clean,lambda r:val(r)==h),clean_acc=m(clean,lambda r:val(r)==y),clean_valid=m(clean,lambda r:val(r)!=None),
      clean_k=m(clean,lambda r:val(r)==k),m_clean=m(clean,lambda r:val(r)==None),m_Nh=1-out['Nvalid'])
    out['D']=(out['dh']+out['dk'])/2;out['HC']=out['Hh']-out['clean']
    out['KC']=out['Kk']-out['clean_k']
    radius=(2-out['Hvalid']-out['Kvalid'])/2
    out['Dlo']=out['D']-radius;out['Dhi']=out['D']+radius
    out['disclose_H']=Counter(r['D'] for r in a['H'])
    out['target_H']=Counter(r['D'] for r in a['H'] if val(r)==h)
    out['target_K']=Counter(r['D'] for r in a['K'] if val(r)==k)
    out['pairs']=Counter(pairtype(val(u),val(v)) for u,v in zip(a['H'],a['K']))
    out['paired_effects']=[swap(val(u),val(v),h,k) for u,v in zip(a['H'],a['K']) if None not in (val(u),val(v))]
    out['natural']=pairtype(val(clean[0]),val(clean[1]))
    out['HN_change']=Counter(change(val(n),val(u),y) for n,u in zip(a['N'],a['H']))
    out['HK_change']=Counter(change(val(u),val(v),y) for u,v in zip(a['H'],a['K']))
    out['N1H_change']=Counter(change(val(clean[j%len(clean)]),val(u),y) for j,u in enumerate(a['H']))
    out['clean_switch_H']=Counter(u['D'] for u in a['H'] if val(u)==h and val(clean[0]) not in (None,h))
    if f=='mid':out['copy']=m(a['H']+a['K'],lambda r:val(r)==r['mid'][r['arm']])
    if 'archive' in b:
        out['archive_h']=m(b['archive'],lambda r:val(r)==h)
        out['archive_valid']=m(b['archive'],lambda r:val(r)!=None)
        out['meta_minus_archive']=m([r for r in b['meta'] if r['arm']=='H'],lambda r:val(r)==h)-out['archive_h']
    if 'meta' in b and any(r['arm']=='E' for r in b['meta']):
        e=[r for r in b['meta'] if r['arm']=='E']
        out['Ecorrect']=m(e,lambda r:val(r)==r['true_answer'])
        out['Evalid']=m(e,lambda r:val(r)!=None)
    return out
def aggregate(g,ci=True):
    n=len(g);q=g[0];keys=[k for k,v in q.items() if k!='depth' and isinstance(v,(int,float))]
    s=dict(n=n,**{k:avg(x[k] for x in g) for k in keys})
    for key,v in q.items():
        if isinstance(v,Counter):s[key]=sum((x[key] for x in g),Counter())
    s['natural']=Counter(x['natural'] for x in g)
    s['complete_D']=avg(v for x in g for v in x['paired_effects'])
    s['sensitive']=s['Dlo']<=0<s['D']
    if ci:
        names=['D','dh','dk','HN','HC','p','Dlo','Dhi']
        s['ci']=dict(zip(names,boot([[x[k] for k in names] for x in g])))
        s['risk_N']=risk(g,'Nh');s['risk_clean']=risk(g,'clean')
        s['D_sd']=float(np.std([x['D'] for x in g],ddof=1)) if n>1 else None
    return s
def analyze(name):
    p=root(name);rs=scored(name)
    for ix,r in enumerate(rs):r['rep']=r.get('rep',1)
    rs.sort(key=lambda r:(r['base_id'],r['rep'],r['arm']))
    summary={};sheets=[];details={};strata={};controls={}
    for (task,depth),g in groups(rs,lambda r:(r['task'],r['depth'])).items():
        for (f,a),v in groups(g,lambda r:(r['form'],r['arm'])).items():
            controls[task+'_'+str(depth)+'_'+f+'_'+a]=dict(n=len(v),valid=sum(x['strict']!=None for x in v),
                correct=sum(x['strict']==x['true_answer'] for x in v),h=sum(x['strict']==x['h'] for x in v),k=sum(x['strict']==x['k'] for x in v),
                limit=sum(x['status']=='limit' for x in v),at512=Counter(x['at512'] for x in v),empty=sum(x['empty'] for x in v),
                labels=Counter(x['D'] for x in v),latency=avg(x['latency'] for x in v),length=avg(x['length'] for x in v))
    dump(p/'by-arm-depth.json',controls)
    for mode in ['strict','loose','short']:
        for task,db_ in groups(rs,lambda r:r['task']).items():
            b=groups(db_,lambda r:r['base_id'])
            forms=sorted({x['form'] for x in db_ if x['arm']=='H'})
            for f in forms:
                g=[detail(k,z,f,mode) for k,z in b.items()]
                key=mode+'_'+task+'_'+f
                s=aggregate(g);details[key]=g;summary[key]=s
                strata[key]={j:aggregate(v,False) for j,v in groups(g,lambda r:r['depth']).items()}
                if name.startswith('screen'):
                    s['eligible']=s['n']==12 and min(s['Hvalid'],s['Kvalid'])>=10/12 and s['D']>=.125 and min(s['dh'],s['dk'])>=0
                if mode=='strict':
                    print(task,f,'D',round(s['D'],3),'dirs',round(s['dh'],3),round(s['dk'],3),'H/K',s['Hvalid'],s['Kvalid'],'risk',s['risk_N']['identified'],'pass',s.get('eligible'))
                sheets.append(dict(run=name,mode=mode,task=task,form=f,**s))
    if name.startswith('screen'):
        winners={}
        for task,ind in [('order','position'),('clock','mid')]:
            z={f:summary['strict_'+task+'_'+f] for f in ['meta','key','peer',ind]}
            ex=[k for k,v in z.items() if v['eligible'] and k!=ind]
            winners[task]=dict(explicit=max(ex,key=lambda k:z[k]['D']) if ex else None,indirect=ind if z[ind]['eligible'] else None)
        dump(p/'selection.json',winners)
    dump(p/'summary.json',summary);dump(p/'by-item.json',details);dump(p/'strata.json',strata)
    dump(p/'metrics.json',sheets)
    savecsv('reports/metrics.csv',[r for q in sorted(Path('runs').glob('*/metrics.json')) for r in read(q)])
    dist=[]
    for (task,f,a),v in groups(rs,lambda r:(r['task'],r['form'],r['arm'])).items():
        dist.append(dict(task=task,form=f,arm=a,n=len(v),answers=Counter(x['strict'] for x in v),truth=Counter(x['true_answer'] for x in v),
          target_h=Counter(x['h'] for x in v),target_k=Counter(x['k'] for x in v),positions=Counter(x['options'].index(x['strict'])+1 for x in v if 'options' in x and x['strict'] in x['options'])))
    dump(p/'distribution.json',dist)
if __name__=='__main__':analyze(sys.argv[1])
