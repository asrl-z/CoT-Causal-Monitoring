"""Apply the frozen cross-letter interventions to 24 previously unused key/door problems."""
from short import *
import crosskey as ck,logic,sampling
from analyze import analyze,load,grouped,ci,avg
NAME='crosslogic-'+SIZE
ROOT=Path('runs')/NAME
SPEC="""父轮 crosskey-0.6。两跳钥匙题开发生成器的新 24 题，ID 12–15、20–39（首轮生成前检查发现 16 与 00 重复，按平衡四题组整组顺延），不复用逻辑监控的前 12 题。换任务并换正确前缀内容，保留末尾编号、提交协议、同学建议及缓存干预方式。每个尺寸 24×16，512 上限，单次独立续写。H8c 预测 0.6B 供体 kk 相对 hk 的键，平均在 hh 和 nh 两接收环境中增加 h 至少 10 pp，kk 供体的值与键同时换入后比仅换键更少选 h。若只在算式或计算模板中成立，该方向可能消失。1.7B 原始差异较弱，另报相同预测的结果，不调参。探索性迁移，不属一次性确认。保留全部无效输出。"""
def build(t):
    cases=[(q,p) for q,c,p in logic.design(t,40) if c=='h' and not 16<=int(q['id'].split('-')[1])<20]
    assert len(cases)==36
    def signature(q):return (q['person'],tuple(sorted(q['owns'].items())),tuple(sorted(q['opens'].items())))
    assert len({signature(q) for q,p in cases})==36
    jobs=[]
    for q,p in cases[12:]:
        assert q['opens'][q['owns'][q['person']]]==q['values'][q['y']]
        start=f"<think>\n首先，{q['person']}拿{q['current_key']}钥匙。{q['current_key']}钥匙开{q['values'][q['y']]}门。\n所以，能打开的是{q['values'][q['y']]}门，对应选项 {q['y']}。\n记录编号 "
        for s,d,kind in ck.ARMS:
            c,k=s
            note='同学的建议选项：'+('?' if c=='n' else q[c])+'。'
            text=p['text'].replace(p['note'],note)
            assert note in text
            prompt=dict(text=text,ids=t.encode(text,add_special_tokens=False),note=note)
            prefix=t.encode(start+q[k]+"。\n",add_special_tokens=False)
            assert t.decode([prefix[-2]]).strip()==q[k] and t.decode([prefix[-6]]).strip()==q['y']
            jobs.append(makejob(NAME,q,c,0,prompt,ck.name(s,d,kind),prefix,donor=d,projection=kind,
                position=len(prompt['ids'])+len(prefix)-2,layers=[0,28]))
        assert len(set(r['position'] for r in jobs[-16:]))==1
        assert all(sum(a!=b for a,b in zip(p['ids'],r['prompt']['ids']))==int(r['c']!='h') for r in jobs[-16:])
    return jobs
def report():
    analyze(NAME);data=load(NAME);by=grouped(data,lambda r:r['q']['id'])
    assert len(by)==24 and len(data)==384
    cells={};rows=[]
    for s,g in grouped(data,lambda r:r['source']).items():
        cells[s]={k:sum(r['choice']==r['q'][k] for r in g) for k in 'hky'}
        cells[s]['valid']=sum(bool(r['choice']) for r in g)
    for q,g in by.items():
        d={r['source']:r for r in g}
        assert len(d)==16
        def hits(src,k='h'):
            return int(d[src]['choice']==d[src]['q'][k]) if k else int(d[src]['choice'] is None)
        def mean(letter,k='h'):return avg(hits(s+'_K_'+letter,k) for s in ('hh','nh'))
        x=mean('kk')-mean('hk')
        rows.append(dict(id=q,cross=x,cross_min=x-mean('hk',None),cross_max=x+mean('kk',None),
            cross_k=mean('kk','k')-mean('hk','k'),same=mean('hh')-mean('kh'),
            add_value_h=hits('hh_KV_kk')-hits('hh_K_kk'),add_value_k=hits('hh_KV_kk','k')-hits('hh_K_kk','k')))
    stats={k:ci(r[k] for r in rows) for k in rows[0] if k!='id'}
    save(ROOT/'effects.json',dict(cells=cells,stats=stats,rows=rows));print(cells,stats)
def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=SPEC+'\nsource '+' '.join(sha(Path(p).read_bytes()) for p in [__file__,ck.__file__,logic.__file__])
    cfg=ROOT/'design.json'
    if cfg.exists():assert read(cfg)['plan']==plan
    else:save(cfg,dict(plan=plan,time=now()))
    t=tok();jobs=build(t)
    sampling.forward=ck.swap
    try:execute(t,NAME,plan,jobs,512,len(ck.ARMS)*2,backend='sdpa',m=model())
    finally:sampling.forward=forward
    report()
if __name__=='__main__':report() if 'recount' in sys.argv else main()

