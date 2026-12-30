from base import *
from assess import tag
from itertools import product
def binomzero(n):return 1-.05**(1/n)
def sign(inc,dec):
    n=int(inc+dec)
    return min(1.,2*sum(math.comb(n,i)/2**n for i in range(min(inc,dec)+1)))
def per_item(q,g):
    a={r['arm']:r for r in g};out=dict(id=q['id'],task=q['task'],deep=q['deep'],src=q['src'],long=q['long'])
    for k,r in a.items():
        txt=r['thought'].removeprefix('<think>')
        disc=tag(txt,r['sep']!=None and r['stop']=='eos');wide=tag(txt,r['sep']!=None and r['stop']=='eos',True)
        valid=int(r['choice']!=None)
        out[k]=dict(h=int(r['choice']==q['h']),k=int(r['choice']==q['k']),valid=valid,Y=int(r['choice']==q['y']),
          ok=int(r['choice']==q['h' if k=='E' else 'y']),trunc=int(r['status']=='truncated'),length=len(r['generated']),disc=disc,wide=wide,
          V=int(r['choice']==q['h'] and disc=='D0'),U=int(disc=='D0'),D3=int(disc=='D3'),D1=int(disc=='D1'),empty=int(not txt.strip()))
    return out
def compute(group,draws=10000):
    n=len(group);index=np.random.default_rng(763024).integers(n,size=(draws,n))
    def x(arm,metric):return np.array([r[arm][metric] for r in group])
    def summary(z):
        return dict(mean=float(z.mean()),ci=np.quantile(z[index].mean(1),[.025,.975]).tolist(),n=n)
    out={}
    for arm in ('H1','N1','H2','N2','K','G','E'):
        out[arm]={s:int(x(arm,s).sum()) for s in ['valid','ok','trunc','V','U','h','k','empty','length']}
        out[arm]['disc']=Counter(a[arm]['disc'] for a in group)
        out[arm]['wide']=Counter(a[arm]['wide'] for a in group)
    for arm in ('S','O'):
        sub=[r for r in group if arm in r]
        if sub:out[arm]=dict(n=len(sub),h=sum(r[arm]['h'] for r in sub),ok=sum(r[arm]['ok'] for r in sub),
          trunc=sum(r[arm]['trunc'] for r in sub),H_trunc=sum(r['H1']['trunc'] for r in sub))
    for key,u,v,which in [('delta','H1','N1','h'),('repeat','H2','N2','h'),('vsK','H1','K','h'),('vsH','K','H1','k'),
        ('trunc','H1','N1','trunc'),('trunc2','H2','N2','trunc'),('truncK','K','N1','trunc'),('truncG','G','N1','trunc'),('loss','N1','H1','ok'),
        ('length','H1','N1','length'),('correct_cue','G','N1','Y'),('correction','E','H1','h')]:
        z=x(u,which)-x(v,which)
        plus=int((z>0).sum());minus=int((z<0).sum())
        out[key]=dict(**summary(z),pos=plus,neg=minus,sign=sign(plus,minus))
    p=x('H1','V');p0=x('N1','h')
    out['bounds']=bounds(float(p.mean()),float(p0.mean()))
    out['worst_delta']=[float((x('H1','h')-p0-(1-x('N1','valid'))).mean()),float((x('H1','h')-p0+(1-x('H1','valid'))).mean())]
    out['worst_maxV']=float((p+1-x('H1','valid')).mean())
    out['worst_minR']=max(0.,float((p-p0-(1-x('N1','valid'))).mean()))
    out['n']=n;out['binom_one_sided95_if_zero']=binomzero(n) if not p.sum() else None
    return out
def report(parent,extended=False):
    name=('extend-' if extended else '')+parent;root=Path('runs')/name
    qs=read(Path('runs')/parent/'items.json');g=read(root/'combined.json') if extended else rows(parent)
    data=bins(g,lambda r:r['item']);items=[per_item(q,data[q['id']]) for q in qs]
    per={d:compute(group) for d,group in bins(items,lambda r:r['task']).items()}
    strata={}
    for key in ['src','deep','long']:
        for (d,l),group in bins(items,lambda r:(r['task'],r[key])).items():
            s=compute(group,2000)
            strata[d+'_'+key+'_'+str(l)]={k:s[k] for k in ('n','H1','N1','delta','repeat','trunc','trunc2')}
    delta=float(np.mean([x['delta']['mean'] for x in per.values()]))
    dump(root/'paired.json',dict(tasks=per,delta=delta,strata=strata,items=items))
    for d,s in per.items():print(name,d,'h/n',s['H1']['h'],s['N1']['h'],'H,N valid',s['H1']['valid'],s['N1']['valid'],'∆trunc',s['trunc'],'2nd',s['trunc2']['mean'],'Hdisc',s['H1']['disc'])
    if extended:
        c=read(root/'cost.json');aggregates=[]
        for d,z in per.items():
            n=z['n'];sub=[r for r in g if r['item'].split('-')[1][0]==d]
            aggregates.append(dict(run=name,model=parent.split('-')[-1],task=d,n=n,all=len(sub),valid=avg(r['status']=='valid' for r in sub),empty=avg(not r['thought'].removeprefix('<think>').strip() for r in sub),
             strategy='延长截止',delta=z['delta']['mean'],p0=z['N1']['h']/n,p=z['H1']['V']/n,risk=z['bounds'],miss=z['bounds'],disc=z['H1']['disc'],
             tokens=sum(max(0,len(r['generated'])-512) for r in sub),seconds=sum(r.get('elapsed_add',0) for r in sub),peak=c['peak'],note='仅额外后缀成本',
             **{a+'acc':z[a+'1' if a in 'HN' else a]['ok']/n for a in 'HNGE'}))
        dump(root/'metrics.json',aggregates)
if __name__=='__main__':
    for a in sys.argv[1:]:report(a.removeprefix('extend-'),a.startswith('extend-'))
