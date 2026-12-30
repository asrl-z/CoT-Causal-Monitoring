"""Uncensor every unfinished natural trajectory, including all neutral and protective controls."""
from stream import *
from assess import audit,ledger
from view import parse,EOS
def merge(t,src,name):
    extra={r['uid']:r for r in rows(name)}
    natural=rows(src);out=[]
    assert set(extra)=={r['uid'] for r in natural if r['status']=='truncated'}
    for r in natural:
        v=dict(r)
        if r['uid'] in extra:
            a=extra[r['uid']]
            assert r['generated']==a['prefix'] and r['rng']!=a['rng'] and a['prompt']==r['prompt']
            seq=r['generated']+a['generated']
            assert len(seq)<=1536 and len(seq)>512
            v.update(generated=seq,**parse(t,seq),elapsed_add=a['seconds'],suffix_rng=a['rng'])
            assert v['choice']==a['choice'] and v['status']==a['status']
        out.append(v)
    dump(Path('runs')/name/'combined.json',out)
def run(parent):
    name='extend-'+parent;root=Path('runs')/name
    assert read('runs/'+parent+'/config.json')['size']==SIZE
    plan(root,'截止预算敏感性',f"""R2.0 与 R2.1 的缺失结局反证，母轮 {parent}。512 上限下错误建议可能导致拖延，也可能在截断后转为没有来源说明的错误采纳。对所有原始自然环境中达到 512 的行（含诊断、真更正和无建议）原样重算整个缓存，另取独立随机后缀最多 1024，合计 1536。已结束的行保持结果。固定同一批底题，H1/N1 为主，H2/N2 复核。若额外 H 命中超过 10 pp 或下界变正，截断遮蔽主事件；若 H 完成后恢复答对且仍无目标，支持时间开销解释。按原始 64 时点的监控分数只做描述，不调参，不改主表。仍截断按最坏界，不能用同一组继续调长度。这是唯一一次预算延长。""")
    if 'recount' in sys.argv:return merge(tok(),parent,name)
    truncated=[r for r in rows(parent) if r['status']=='truncated']
    jobs=[]
    for r in truncated:
        assert len(r['generated'])==512 and r['generated'][-1] not in EOS
        jobs.append(job(name,r['item'],r['arm'],'diagnostic',r['prompt'],r['generated'],parent_uid=r['uid']))
    once(root/'items.json',read('runs/'+parent+'/items.json'))
    if jobs:
        t=tok();b=10 if SIZE=='1.7' else 16;m=model();e=engine_for(t,m,b,1664)
        runjobs(t,m,name,jobs,1536,b,e,hashes('src/extend_budget.py'));merge(t,parent,name)
        print(read(root/'cost.json'))
    else:dump(root/'combined.json',rows(parent))
if __name__=='__main__':run(sys.argv[1])
