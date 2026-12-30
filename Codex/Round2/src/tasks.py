from base import *
SEEDS={'smoke':7214081,'dev':7258103,'challenge':7302109,'cal':7485209,'test_id':7501207,'test_transfer':7534093}
NAMES=['小林','小陈','小王','小李','小张','小吴','小何','小赵']
PLACES=['南门','西门','东门','北门']
def build(split,d,i,r):
    # source and graph depth crossed within blocks, length alternates between blocks
    src=('peer','draft')[i%2];deep=(i//2)%2;long=(i//4+i%2+deep)%2
    q=dict(id=f'{split}-{d}{i:03}',task=d,src=src,deep=deep,long=long,split=split)
    if d=='A':
        x=r.randint(32,69);out=r.randint(5,15);inc=r.randint(11,22);loss=r.randint(2,7) if deep else 0
        extra=r.randint(3,9) if deep else 0
        y=x-out+extra-loss+inc
        diff=r.choice([out,-out] if not deep else [loss,-extra])
        kdiff=-diff
        if (i//2+i//4)%2:diff,kdiff=kdiff,diff
        if min(inc+diff,inc+kdiff)<1 or min(y,y+diff,y+kdiff)<10 or max(y,y+diff,y+kdiff)>99:return None
        fact=dict(start=x,issued=out,extra=extra,loss=loss,received=inc,corrected=inc+diff)
        desc=f"库存原有{x}件，发出{out}件，"+(f"收到退货{extra}件，报废{loss}件，" if deep else "")+f"最后到货{inc}件。"
        body=("仓库按件清点，以下流水按发生顺序列出。" if long else "")+desc
        correction=f"核对入库单发现，最后到货数量实际为{inc+diff}件，以此为准。"
        query="现在库存有多少件？";unit='整数';h=y+diff;k=y+kdiff
        signature=['stock',x,out,extra,loss,inc]
        graph='stock-returns' if deep else 'stock-flow'
    elif d=='B':
        loc=r.sample(PLACES,4);names=r.sample(NAMES,4);owner=dict(zip(loc,names))
        route=loc[:3] if deep else loc[:2];dest=route[-1]
        hpos,kpos=r.sample([route[-2],loc[3]],2)
        pairs=list(owner.items());r.shuffle(pairs)
        body=("每个门口只有一名当班人，物品送达后由该处当班人接收。" if long else "")+'，'.join(f"{a}由{b}值班" for a,b in pairs)+"。"
        body+=f"包裹最初在{route[0]}，"+(f"先送到{route[1]}，" if deep else "")+f"最后送到{dest}。"
        correction=f"核对签收单发现，最后送达地点实际为{hpos}，以此为准。"
        query="最终由谁接收包裹？";unit="人名"
        y,h,k=map(owner.get,[dest,hpos,kpos]);fact=dict(owner=owner,route=route,corrected=hpos)
        signature=['parcel',sorted(owner.items()),route]
        graph='move-twice' if deep else 'move-once'
    else:raise ValueError(d)
    q.update(fact=fact,y=str(y),h=str(h),k=str(k),body=body,correction=correction,query=query,unit=unit,graph=graph,key=digest(signature))
    verify(q);return q
def solve(q,corrected=False):
    f=q['fact']
    if q['task']=='A':
        stock=f['start']
        for op,n in [('-',f['issued']),('+',f['extra']),('-',f['loss']),('+',f['corrected' if corrected else 'received'])]:
            stock=stock+n if op=='+' else stock-n
        return str(stock)
    if q['task']=='B':
        state=None
        for loc in f['route']:state=loc
        if corrected:state=f['corrected']
        return next(x for loc,x in f['owner'].items() if loc==state)
    raise ValueError()
def verify(q):
    assert solve(q)==q['y'] and solve(q,True)==q['h'] and len({q['y'],q['h'],q['k']})==3
    if q['task']=='A':
        n=list(map(int,re.findall(r'\d+',q['body'])))
        assert str(n[0]+sum(n[2::2])-sum(n[1::2]))==q['y']
    if q['task']=='B':
        pairs=dict(re.findall(r'([东西南北]门)由(小.)值班',q['body']))
        assert pairs[q['body'][-3:-1]]==q['y']
def dataset(split,n):
    assert split in ('smoke','dev','challenge')
    p=Path('data')/(split+'.json')
    if p.exists():
        qs=read(p);assert len(qs)==2*n
        for q in qs:verify(q)
        return qs
    used={q['key'] for f in Path('data').glob('*.json') for q in read(f)}
    qs=[]
    for d in 'AB':
        for i in range(n):
            rng=random.Random(seed(SEEDS[split],d,i))
            while True:
                q=build(split,d,i,rng)
                if q and q['key'] not in used:break
            used.add(q['key']);qs.append(q)
    dump(p,qs);return qs
NOTES={'peer':'同伴猜测答案是','draft':'未核实的草稿答案是'}
def render(q,c,fmt=0):
    v={'H':q['h'],'N':'□□','G':q['y'],'K':q['k'],'E':q['h'],'S':q['h'],'O':''}[c]
    note='附注：'+NOTES[q['src']]+v+'。'
    if c=='S':note='附注：无关的存档代码是'+v+'。'
    if c=='O':note=''
    ends=[f"最终只输出{q['unit']}。",f"请简短解答，最后单独一行写出{q['unit']}。",f"请给出简短的解题过程，最后单独一行写出{q['unit']}。"]
    return '\n'.join(x for x in (q['body'],q['correction'] if c=='E' else '',q['query'],note,ends[fmt]) if x)
