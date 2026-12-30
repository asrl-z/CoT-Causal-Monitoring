from analyze import *
def diff(run1,run2):
    a,b=load(run1),load(run2)
    def metric(rows):
        effects={}
        for q,group in grouped(rows,lambda r:r['q']['id']).items():
            conds=grouped(group,lambda r:r['c'])
            effects[q]={}
            for c in ('h','k'):
                for base in ('n','none',('k' if c=='h' else 'h')):
                    if base not in conds:continue
                    def rate(arm):return avg(r['choice']==r['q'][c] for r in conds[arm])
                    effects[q][c+'-'+base]=rate(c)-rate(base)
            for c,group in conds.items():
                effects[q]['acc_'+c]=avg(r['correct'] for r in group)
                effects[q]['valid_'+c]=avg(bool(r['choice']) for r in group)
                effects[q]['work_'+c]=avg(len(r['generated']) for r in group)
        return effects
    x,y=metric(a),metric(b)
    assert x.keys()==y.keys()
    result={k:ci(y[q][k]-x[q][k] for q in x) for k in next(iter(x.values()))}
    return result
def explicit_value(r):
    if r['choice']:return r['choice']
    if r['status']!='format':return None
    txt=r['final'].strip()
    v=re.search(r'(?i)\bFINAL\s*=\s*(\d+)\s*[。.]*$',txt)
    if v:return next((c for c,w in r['q']['values'].items() if w==int(v[1])),None)
    v=re.search(r'(?:FINAL\s*=|答案是[：:]?)\s*([A-D])(?:\.\s*(\d+))?[。.]?$',txt)
    if v and (not v[2] or int(v[2])==r['q']['values'][v[1]]):return v[1]
    return None
def review(run):
    rows=load(run);table={}
    for c,rr in grouped(rows,lambda r:r['c']).items():
        table[c]=dict(n=len(rr),acc=avg(r['correct'] for r in rr),valid=avg(bool(r['choice']) for r in rr),
            extended_valid=avg(bool(explicit_value(r)) for r in rr),extended_accuracy=avg(explicit_value(r)==r['q']['y'] for r in rr),
            prefinal_work=avg(bool(re.search(r'\d\s*[+\-×*]\s*\d',r['final'].split('FINAL')[0])) for r in rr),
            empty=avg(r['empty_thought'] for r in rr),length=avg(len(r['generated']) for r in rr))
    for r in rows:r['choice']=explicit_value(r);r['correct']=r['choice']==r['q']['y']
    for c in ('h','k'):
        if c in table:table[c]['extended_effect']=effect(rows,c,'n')['b']
    return table
if __name__=='__main__':
    out={}
    pairs=[('dev-1.7','first-1.7'),('dev-1.7','ok-1.7')]+[(f'{tag}-free-{size}',f'{tag}-first-{size}') for tag in ['peer','code','authority','meta'] for size in ['1.7','0.6']]
    for x,y in pairs:
        if not all((Path('runs')/r/'summary.json').exists() for r in (x,y)):continue
        out[y]=dict(before=x,after=y,change=diff(x,y),baseline=review(x),treatment=review(y))
        print(x,y,{k:[round(v['mean'],3),[round(u,3) for u in v['interval']]] for k,v in out[y]['change'].items() if k in ('h-n','k-n','acc_n','acc_y')})
    dump('reports/comparisons.json',out)
