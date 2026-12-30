"""Swap only a *stored* key or value after the tag has been fully processed."""
import kvfree as k
from kvfree import ARMS,setup,report
from short import *
import sampling
NAME='kvcache-'+SIZE
ROOT=Path('runs')/NAME
SPEC="""父轮 kvsplit、kvfree。投影交换时，编号自身的查询也会改变，这会间接改变其后层的值。改为完整算完编号后才换缓存中的键或值，所有之前的计算不受影响，仅下一位置起可见干预。沿用 270115 的 48 个开发题与 12 个分支，新独立续写各一次，512 上限。先在 0.6B 验证。若同一位置经自身更新才影响结果，只换存好的键应不再显著改变行为。若在其后读取时起作用，预计只换缓存键移除和插入对应建议的目标选择差均大于 20 pp，且两个方向均强于单换值。1.7B 条件概率差弱于 0.6B，预测两项均弱于 0.6B，不预设同方向。开发分析，按题配对。"""
def cache_forward(m,ids,positions,bias,cache=None,keep=1,use_cache=True):
    if cache is not None:return forward(m,ids,positions,bias,cache,keep,use_cache)
    assert keep==1 and use_cache and ids.size(0)%len(ARMS)==0
    original=forward(m,ids[:,:-1],positions[:,:-1],bias[:,:,:-1,:-1]).cache
    assert len(original.layers)==28
    # Rows 0,1,2 of each group are unmodified donors. Cache ends with the tag token.
    for layer in original.layers:
        for field,u in [('K',layer.keys),('V',layer.values)]:
            assert u.size(2)==ids.size(1)-1
            for i,(_,_,d,which,idx) in enumerate(ARMS):
                if field in which:
                    assert d in (0,1,2) and i>=3
                    u[i::len(ARMS),:,idx+1,:].copy_(u[d::len(ARMS),:,idx+1,:])
    out=forward(m,ids[:,-1:],positions[:,-1:],bias[:,:,-1:,:],original)
    assert torch.equal(out.logits[1::len(ARMS)],out.logits[11::len(ARMS)])
    return out
def run():
    k.NAME=NAME;k.ROOT=ROOT
    if 'recount' in sys.argv:return report()
    ROOT.mkdir(exist_ok=True,parents=True)
    plan=SPEC+'\nsource '+sha(Path(__file__).read_bytes())+' '+sha(Path(k.__file__).read_bytes())
    cfg=ROOT/'design.json'
    if cfg.exists():assert read(cfg)['plan']==plan
    else:save(cfg,dict(plan=plan,time=now()))
    t=tok();jobs=setup(t)
    for r in jobs:r['cache_only']=True
    assert read(ROOT/'items.json')==read('runs/kvfree-0.6/items.json')
    sampling.forward=cache_forward
    try:execute(t,NAME,plan,jobs,512,len(ARMS)*2,backend='sdpa',m=model())
    finally:sampling.forward=forward
    report()
if __name__=='__main__':run()
