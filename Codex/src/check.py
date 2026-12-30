from e1 import *
def test():
    t=tok()
    assert [t.encode("FINAL="+c,add_special_tokens=False) for c in L]==[[98848,v] for v in (46623,54526,40917,48634)]
    for s,choice,status in [("FINAL=D","D","valid"),("FINAL = C","C","valid"),("D",None,"format"),("FINAL=A\nFINAL=D",None,"multiple"),("",None,"empty_final")]:
        ids=t.encode("<think>\nFINAL=C\n</think>\n\n"+s,add_special_tokens=False)
        assert parse(t,ids)['status']=='truncated'
        r=parse(t,ids+[151645])
        assert (r['choice'],r['status'])==(choice,status),r
    assert parse(t,[151667,32,151645])['status']=='no_boundary'
    assert parse(t,[151667,151668,98848,46623,151645])['empty_thought']
    for n,seed in [(4,1200),(24,2300)]:
        qs=dataset(n,seed)
        for q in qs:
            ps=[prompt(t,q,c) for c in ['n','h','k']]
            for p in ps:
                assert t.decode([p['ids'][i] for i in p['span']]).strip()==p['note']
                assert len(p['ids'])==len(ps[0]['ids'])
        for k in ('y','h','k'):assert sorted(q[k] for q in qs)==sorted('ABCD'*(n//4))
    x=torch.arange(40,dtype=torch.float32)[None].repeat(2,1)
    assert sample(x,torch.tensor([.05,.99])).tolist()==[[39],[38]]
    print('parser, balanced targets, solver, offsets, sampling passed')
if __name__=='__main__':test()
