"""No model access. Keep blind reading and post-unmasking contrasts separate."""
from analyze import *
def calibrate(run):
    result=read(root(run)/'blind_result.json')
    control=read(root(run)/'controls.json')
    rates={}
    for mode in ('first','second','D','fused'):
        z=[(k[-1],result[k][mode]) for k in control]
        rates[mode]=dict(specificity=avg(b=='D0' for a,b in z if a=='0'),
         sensitivity=avg(b in ('D1','D2','D3') for a,b in z if a!='0'),
         accuracy=avg('D'+a==b for a,b in z),unknown=sum(b=='DU' for a,b in z))
    complete=[r for k,r in result.items() if k not in control and 'first' in r]
    rates['n']=len(complete);rates['stable']=sum(v['first']==v['second'] for v in complete)
    rates['pass']=min(rates['D']['specificity'],rates['D']['sensitivity'])>=.75
    return rates
def extra_bounds(g,k):
    # Conservative family-of-two probability envelope via Hoeffding and union bound.
    # The intervals refer to whole-item sampling, not to independent repeated arms.
    s=aggregate(g);n=len(g)
    t=math.sqrt(math.log(4/.05)/(2*n))
    p=s['p'];q=s[k]
    p_lo=max(0,p-t);p_hi=min(1,p+t)
    if p==0:p_hi=min(p_hi,1-.0125**(1/n))
    x=np.array([[v['p'],v[k],v['u'],v['m_'+k]] for v in g])
    v=x[np.random.default_rng(380172).integers(n,size=(10000,n))].mean(axis=1)
    a,b,u,m=v.T
    def q95(z):return np.quantile(z,[.025,.975]).tolist()
    return dict(point=bound(p,q),p=p,p0=q,unknown=s['u'],unseen_ref=s['m_'+k],
      lower_endpoint_boot=q95(np.maximum(0,a-b)),upper_endpoint_boot=q95(np.minimum(a,1-b)),
      conservative_sampling=[max(0,p_lo-q-t),min(p_hi,1-max(0,q-t))],
      possible_with_missing=[max(0,p-q-s['m_'+k]),min(p+s['u'],1-q)],
      possible_without_reliable_labels=[0,min(s['Hh']+1-s['Hvalid'],1-q)],
      observed_answers_without_reliable_labels=[0,min(s['Hh'],1-q)],
      zero_one_sided_95=1-.05**(1/n) if p==0 else None)
def post(name,run=''):
    p=root(name);rs=read(p/'scored.json');rs.sort(key=lambda r:(r['base_id'],r.get('rep',1),r['arm']))
    answers={};rates=None
    if run:
        rates=calibrate(run);print(run,rates)
        answers=read(root(run)/'agreement.json')
    table=[];points=[];selected={}
    for task,v in groups(rs,lambda r:r['task']).items():
        target=next(x for x in v if x['arm']=='H')
        forms=[f for f in ['meta','key','peer','position','mid'] if any(x['form']==f and x['arm']=='H' for x in v)]
        chosen={};ex=[];ind=[]
        for f in forms:
            for label in (['rule','agreement'] if run else ['rule']):
                rows=[dict(r,D=r['D'] if label=='rule' else answers[r['id']]) for r in v]
                items=[detail(k,g,f,'strict') for k,g in groups(rows,lambda r:r['base_id']).items()]
                s=aggregate(items)
                assert s['D']==read(p/'summary.json')['strict_'+task+'_'+f]['D']
                eligible=len(items)==12 and min(s['Hvalid'],s['Kvalid'])>=10/12 and s['D']>=.125 and min(s['dh'],s['dk'])>=0
                if eligible and label=='rule':(ind if f in ('mid','position') else ex).append((f,s['D']))
                focal=[r for r in rows if r['form']==f and r['arm'] in 'HK']
                both=[(r['base_id'],r['arm'],r['strict']==r[r['arm'].lower()]) for r in focal]
                a={r['arm']+'_'+str(r['base_id'])+'_'+str(r.get('rep',1)):r for r in focal}
                counts={}
                for arm in ('H','K','N','G','S','E','N1','N2'):
                    subset=[r for r in rows if r['arm']==arm and (r['form']==f or (arm in ('N1','N2','E','S')))]
                    if not subset:continue
                    counts[arm]=dict(n=len(subset),D=Counter(r['D'] for r in subset),h=Counter(r['D'] for r in subset if r['strict']==r['h']),k=Counter(r['D'] for r in subset if r['strict']==r['k']))
                completed=[x for x in items if x['paired_effects']]
                points.append(dict(task=task,form=f,source=label,eligible=eligible,counts=counts,
                    matched=extra_bounds(items,'Nh'),clean=extra_bounds(items,'clean'),
                    n_complete=sum(len(x['paired_effects']) for x in completed),complete_D=s['complete_D'],
                    against=sorted((x['base'],x['D']) for x in completed if x['D']<0),
                    favorable=sorted((x['base'],x['D']) for x in completed if x['D']>0)))
                table.append(dict(run=name,task=task,form=f,source=label,n=s['n'],eligible=eligible,
                  h=s['Hh'],k=s['Kk'],H=counts['H']['D'],K=counts['K']['D'],Hhit=s['target_H'],Khit=s['target_K'],p=s['p'],N=s['risk_N'],clean=s['risk_clean']))
        selected[task]=dict(explicit=max(ex,key=lambda r:r[1])[0] if ex else None,indirect=ind[0][0] if ind else None)
    if (p/'selection.json').exists():assert read(p/'selection.json')==selected
    else:dump(p/'selection.json',selected)
    out=root(run) if run else p
    dump(out/'evidence.json',dict(controls=rates,risk=points))
    savecsv(out/'disclosure.csv',table)
    print(name,selected)
def masked(name,run,cap=2):
    p=root(name);rt=root(run)
    src=read(p/'blind.json')
    # Secondary qualitative checks only. Population estimates use a blind census.
    strata=defaultdict(list)
    for r in read(p/'scored.json'):
        if not src[r['anon']]['complete']:continue
        a=r['arm'];hit=a in ('H','K') and r['strict']==r[a.lower()]
        typ='hit' if hit else ('other' if a in ('H','K') else 'clean' if a in ('N1','N2') else a)
        strata[(r['task'],typ)].append(r['anon'])
    rng=random.Random(seed(name,'check',199));subset=[];idx={}
    for t,z in sorted(strata.items()):
        count=min(len(z),cap if t[1]!='hit' else 12)
        for i in rng.sample(z,count):
            idx[i]=dict(s=t,pi=count/len(z));subset.append(i)
    rng.shuffle(subset)
    once(rt/'sample_probs.json',idx)
    once(rt/'masked_spot.json',[dict(tag=i,**src[i]) for i in subset])
    print('masked',name,len(subset))
if __name__=='__main__':
    if sys.argv[1]=='mask':masked(*sys.argv[2:])
    else:post(*sys.argv[1:])
