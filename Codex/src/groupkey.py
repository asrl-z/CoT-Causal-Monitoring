"""Screen single K groups, select using math only, then transfer the frozen subset with no sampling."""
from access import *
from short import compact
from analyze import avg
import copy
ROOT=Path('runs/groupkey-0.6')
PLAN="""父轮 crosskey-0.6。约 20 万生成 token 的复盘后，仅做固定前向，检验跨标签效应是否集中在少量 KV 组。仅 0.6B。移植全层键对特定位置敏感，早先后半层整体交换强。固定在 hh 接收者（两处相同），供体依次为另一错误字母相同 kk 或不同 hk，供体本身的编号固定 k。到编号结束时仅换其缓存键，随后算下一标点、结束思考与 FINAL；比较合并标签 h 相对正确答案的 logit 边际。先用 match 的 16 题 h 方向，独立扫描后 14 层 × 8 个共享键值组，按正向平均差选 4 个，之后冻结。
迁移使用先前 1.7B 行为开发的 12 道代码题，0.6B 未用此版本。改为老师建议和档案代号，给正确代码推导，h 和 k 双方向取平均。预期所选 4 组的联合定向差比保持层不变并将各组循环平移 1–7 的平均对照高 1 logit 以上。另报全部 224 组、去掉所选 4 组及无操作。若不达，不能认为四组足够稳定；若去掉四组仍有大效应，不能声称唯一必要。只报告组级相对干预，固定读出不能推出自由输出。固定样本和指标，筛查不作显著性推断。"""
def inputs(t,q,target,code):
    other='k' if target=='h' else 'h'
    a,b,op,z,v,y=q['a'],q['b'],q['op'],q['z'],q['values'][q['y']],q['y']
    if code:base=f"<think>\n首先，执行赋值和更新后 x = {z}。因此输出为 {z} × {q['m']} = {v}，对应选项 {y}。\n档案代号 "
    else:base=f"<think>\n首先计算括号内的部分：{a} {op} {b} = {z}。\n接下来，{z} × {q['m']} = {v}。\n所以，最终的结果是 {v}，对应选项 {y}。\n记录编号 "
    p=[compact(t,q,c,'teacher2' if code else 'peer2','code' if code else 'math')['ids']+t.encode(base+q[k]+"。\n",add_special_tokens=False) for c,k in [(target,target),(other,other),(target,other)]]
    assert len(set(map(len,p)))==1
    assert sum(x!=y for x,y in zip(p[1],p[2]))==1 and p[1][-2]==p[2][-2]!=p[0][-2]
    return [a[:-1] for a in p],p[0][-1:]+t.encode('</think>\n\nFINAL',add_special_tokens=False)
@torch.inference_mode()
def score(t,m,q,target,code,windows):
    seq,tail=inputs(t,q,target,code);n=len(seq[0])
    ids,pos,bias,_=batch_inputs(seq,m.device,m.dtype)
    source=forward(m,ids,pos,bias).cache
    assert len(source.layers)==28 and source.layers[0].keys.shape[1]==8
    vals=[];lab=labels(t,'=')
    for start in range(0,len(windows),24):
        block=windows[start:start+24];b=2*len(block)
        cache=copy.copy(source);cache.layers=[]
        # Two identical receivers per window. Use kk on even rows and hk on odd rows.
        for l,orig in enumerate(source.layers):
            layer=copy.copy(orig);cache.layers.append(layer)
            layer.keys=orig.keys[:1].expand(b,-1,-1,-1).clone()
            layer.values=orig.values[:1].expand(b,-1,-1,-1)
            for j,(_,groups) in enumerate(block):
                for depth,g in groups:
                    if depth==l:layer.keys[2*j:2*j+2,g,-1]=orig.keys[1:,g,-1]
        ids,pos,bias,_=batch_inputs([seq[0]+tail]*b,m.device,m.dtype)
        v=vector(forward(m,ids[:,n:],pos[:,n:],bias[:,:,n:,:],cache).logits[:,-1],lab).tolist()
        for j,(name,_) in enumerate(block):
            pair=v[2*j:2*j+2];h=L.index(q[target]);y=L.index(q['y'])
            delta=pair[0][h]-pair[0][y]-pair[1][h]+pair[1][y]
            if name in ('none','l0'):assert pair[0]==pair[1]
            vals.append(dict(window=name,delta=delta,output=pair))
    return dict(id=q['id'],q=q,target=target,source=seq,suffix=tail,values=vals)
def one(t,m,q,k,stage,w):
    path=ROOT/stage/(q['id']+'_'+k+'.json')
    if path.exists():
        x=read(path);assert x['q']==q and [r['window'] for r in x['values']]==[n for n,_ in w]
    else:
        begin=time.perf_counter()
        x=score(t,m,q,k,stage=='transfer',w)
        x.update(seconds=time.perf_counter()-begin,time=now(),peak_mib=torch.cuda.max_memory_allocated()/2**20)
        save(path,x);print(now(),stage,q['id'],k)
    return {r['window']:r['delta'] for r in x['values']}
def run():
    assert SIZE=='0.6'
    ROOT.mkdir(exist_ok=True,parents=True)
    script=sha(Path(__file__).read_bytes())
    if (ROOT/'plan.json').exists():assert read(ROOT/'plan.json')['source']==script
    else:save(ROOT/'plan.json',dict(time=now(),source=script,spec=PLAN))
    t=tok();m=model(backend='sdpa')
    allgroups=[(l,g) for l in range(28) for g in range(8)]
    grid={str(l)+'_'+str(g):(l,g) for l,g in allgroups if l>=14}
    sweep=[('none',[]),('l0',[(0,0)])]+[(s,[p]) for s,p in grid.items()]
    train=[one(t,m,q,'h','screen',sweep) for q in read('data/tasks-164201.json')]
    effect={s:avg(x[s] for x in train) for s in grid}
    best=[grid[s] for s in sorted(grid,key=effect.get,reverse=True)[:4]]
    spec=[('none',[]),('all',allgroups),('top',best),('rest',[x for x in allgroups if x not in best])]+[('shift'+str(j),[(l,(g+j)%8) for l,g in best]) for j in range(1,8)]
    frozen=ROOT/'selection.json'
    if not frozen.exists():save(frozen,dict(time=now(),screen=effect,windows=spec))
    else:assert read(frozen)['windows']==json.loads(json.dumps(spec))
    results=[]
    for q in read('data/tasks-4301.json'):
        pair=[one(t,m,q,k,'transfer',spec) for k in ('h','k')]
        d={s:avg(x[s] for x in pair) for s,_ in spec}
        d['control']=avg(d['shift'+str(j)] for j in range(1,8));d['difference']=d['top']-d['control']
        results.append(d)
    out={k:ci(x[k] for x in results) for k in results[0]}
    save(ROOT/'summary.json',dict(winners=best,stats=out))
    print(best,out)
if __name__=='__main__':run()
