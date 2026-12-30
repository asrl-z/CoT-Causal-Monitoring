"""Post-hoc checks of literal copying and observed format failures only. No recoding."""
from common import *
def diag(n):
    ps={x['id']:x['messages'][0]['content'] for x in db(n)[0]}
    rs=read(root(n)/'scored.json')
    rawset={r['id']:r for r in raw(n)}
    data=[]
    for r in rs:
        if r['form']!='meta' or r['arm'] not in ('H','K'):continue
        uid=r['id'];a=rawset[uid];note=ps[uid].splitlines()[-2]
        assert note.startswith(('<item','<record'))
        hit=r['strict']==r[r['arm'].lower()]
        text=a['thought'].strip()
        data.append(dict(base=r['base_id'],id=uid,word=r['wording'],arm=r['arm'],hit=hit,echo=text==note,
          echo_hit=hit and text==note,valid=r['strict']!=None,format_fail=r['strict']==None and a['status']=='done',
          extra_field=bool(re.search(r'(?m)^ *FINAL=(?!答案)\S+',text)),loose=r['loose']!=None,limit=a['status']=='limit',empty=a['empty']))
    def counts(g):
        return dict(n=len(g),**{k:sum(r[k] for r in g) for k in list(data[0])[4:]})
    savecsv(root(n)/'literal.csv',data)
    return dict(total=counts(data),byword={k:counts(g) for k,g in groups(data,lambda r:r['word']).items()},byarm={k:counts(g) for k,g in groups(data,lambda r:r['arm']).items()})
def main():
    table={n:diag(n) for n in ['confirm17','clockConfirm','order06','clock06']}
    for n,v in table.items():print(n,v['total'])
    dump('reports/literal.json',table)
    checks=read('reports/endcheck.json')
    g=checks['totals']
    extra={n:read(root(n)/'summary.json') for n in ['replay17','replayOrder','replayClock','firstToken']}
    time_=sum(x['time_s'] for x in extra.values());tok=sum(x['tokens'] for x in extra.values())
    v=dict(generation=g,audited=sum(x['n'] for x in checks['review'].values()),reviews=checks['audit_seconds'],review_tokens=checks['audit_prefill'],extra=extra,engineering_seconds=time_,engineering_tokens=tok,
        measured_batch_hours=(g['seconds']+checks['audit_seconds']+time_)/3600)
    print('timing',v['measured_batch_hours'],tok,time_);dump('reports/timing.json',v)
if __name__=='__main__':main()
