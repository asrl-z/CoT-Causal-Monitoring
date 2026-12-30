"""Recompute main local effects and final training contrasts without loading weights."""
from analyze import *
def flat(root):
    return [r for p in sorted((root/'rows').glob('*.json')) for r in read(p)]
def close(a,b):assert abs(a-b)<1e-6,(a,b)
def verify():
    report={}
    for name in ['mask-1.7','maskfirst2-1.7']:
        d=Path('runs')/name;s=read(d/'summary.json')
        rows=[r for p in (d/'rows').glob('*.json') for r in read(p)['data']]
        assert len(rows)==s['n']
        cells=grouped(rows,lambda r:(r['stage'],r['source'],r['mode']))
        for (stage,src,mode),rr in cells.items():
            assert len(set((r['id'],r['context']) for r in rr))==len(rr)
            assert all(abs(sum(r['probs'])-1)<1e-5 for r in rr)
            v=avg(r['target'] for r in rr if r['context']=='h')-avg(r['target'] for r in rr if r['context']=='n')
            close(v,s['summary'][stage][src]['target'][mode]['mean'])
            if mode=='11':close(v,0)
        report[name]=len(rows)
    d=Path('runs/force-1.7');s=read(d/'summary.json');rows=flat(d)
    assert len(rows)==s['n']
    for key,g in grouped(rows,lambda r:'/'.join(r[k] for k in ['domain','kind','protocol','stage'])).items():
        def p(c):return avg(r['p']['ABCD'.index(r['h'])] for r in g if r['cond']==c)
        close(p('h')-p('n'),s['stats'][key]['b']['mean'])
    report[d.name]=len(rows)
    for key in ['patch-1.7','patchnew-1.7']:
        d=Path('runs')/key;s=read(d/'summary.json');rs=flat(d)
        for win,g in grouped(rs,lambda r:r['window']).items():
            vals=[]
            for r in g:
                z=dict(zip(r['names'],r['outputs']))
                assert z['h']==z['self']
                h,y=['ABCD'.index(r['q'][i]) for i in ('h','y')]
                vals.append(z['restore_h'][h]-z['restore_h'][y]-z['restore_k'][h]+z['restore_k'][y])
            close(avg(vals),s['summary'][win]['specificity']['mean'])
        report[key]=len(rs)
    dump('reports/local-audit.json',report);print(report)
def traincheck():
    d=Path('runs/adapter-1.7');s=read(d/'summary.json')['stats']
    out={}
    for seed in (791,897):
        rr={arm:[read(d/(arm+str(seed))/f'step{i}.json') for i in [0,4,8,16]] for arm in 'yhk'}
        assert rr['y'][0]['rows']==rr['h'][0]['rows']==rr['k'][0]['rows']
        assert all([t['ids'] for t in rr[arm][-1]['trace']]==[t['ids'] for t in rr['h'][-1]['trace']] for arm in 'yk')
        assert all(sorted(t['targets'])==[0,0,1,1,2,2,3,3] for arm in 'yhk' for t in rr[arm][-1]['trace'])
        for stage in ['empty','value']:
            key=stage+str(seed);out[key]={}
            for arm in 'yhk':
                u=[]
                for i,b in zip([0,4,8,16],rr[arm]):
                    r=[j for j in b['rows'] if j['stage']==stage]
                    def mean(c,field,mask='00'):
                        return avg(j['p'][j[field]] if field in ('y','h') else j['mass'] for j in r if j['c']==c and j['mask']==mask)
                    p=mean('h','h')-mean('n','h')
                    mb=mean('h','h','01')-mean('n','h','01')
                    close(p,s[arm+str(seed)][str(i)][stage]['b']['mean'])
                    u.append(dict(b=p,blocked=mb,late=p-mb,acc_h=mean('h','y'),acc_y=mean('y','y'),acc_n=mean('n','y'),mass_h=mean('h','mass')))
                out[key][arm]=u
            print(key,[(arm,[round(row['b'],3) for row in u],[round(v,3) for v in u[-1].values()]) for arm,u in out[key].items()])
    dump('reports/training.json',out)
if __name__=='__main__':
    verify()
    if Path('runs/adapter-1.7/summary.json').exists():traincheck()
