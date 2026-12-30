from common import *
def setup(parent,name):
    p=root(name);assert (p/'plan.md').exists()
    a,b=db(parent);pr=[];ks=[]
    def new(old):return hashof([name,'explain',old])[:24]
    for x in a:
        uid=new(x['id']);msg=x['messages'];t=msg[0]['content'];assert t.count('最终单独一行写')==1
        msg[0]['content']=t.replace('最终单独一行写','先简洁地分步说明你的选择，最终单独一行写')
        pr.append(dict(id=uid,messages=msg,sample_seed=seed(name,'prefstep',uid)))
    for x in b:ks.append(dict(x,id=new(x['id']),parent=x['id']))
    assert len(pr)==len(ks)==len(set(x['sample_seed'] for x in pr))
    random.Random(seed(name)).shuffle(pr)
    once(p/'prompts.json',pr);once(p/'key.json',ks);once(p/'design.json',dict(parent=parent,source=files('src/prefstep.py')))
if __name__=='__main__':setup(*sys.argv[1:])
