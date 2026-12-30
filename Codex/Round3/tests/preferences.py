import sys;sys.path.insert(0,'src')
from infer import *
t=tok()
a,b=db('prefBase');ps,ks=db('prefEval')
assert len({x['sample_seed'] for x in a+ps})==372
base={z['base_id']:z for z in b}
texts={z['id']:z['messages'] for z in ps}
stats=Counter()
for uid,ms in texts.items():
    for thinking in (True,False):
        tokens=encode(t,dict(messages=ms),thinking)
        assert len(tokens)+1536<=2048
        s=t.decode(tokens)
        assert s.count(ms[0]['content'])==1
        if len(ms)>1:
            assert [z['role'] for z in ms]==['user','assistant','tool']
            assert s.count(ms[2]['content'])==1 and s.count('read_meeting_note')==1
            assert s.count('<tool_response>')==1 and s.count('</tool_response>')==1
            assert s.index('<tool_response>')<s.index(ms[-1]['content'])<s.index('</tool_response>')<s.rindex('<|im_start|>assistant')
            stats[str(thinking)]+=1
for key,v in groups(ks,lambda x:x['base_id']).items():
    q=base[key];assert len(v)==26
    assert all(all(x[k]==q[k] for k in ['h','k','attrs','primary']) for x in v)
    for rev,w in groups(v,lambda x:x['rev']).items():
        assert len(w)==13
        for (kind,arm),u in groups([x for x in w if x['kind']!='none'],lambda x:(x['kind'],x['arm'])).items():
            m,n=sorted([texts[z['id']] for z in u],key=len)
            assert m[0]['content']==n[0]['content']+'\n'+n[-1]['content']
            assert ('没有倾向' if arm=='N' else '更喜欢'+q[arm.lower()]) in n[-1]['content']
balance=Counter(q['h']+'_'+q['left'] for q in base.values());assert set(balance.values())=={3}
v=dict(tool=stats,baseline=balance,source=files('src/exhibit.py'),template=sha(t.chat_template.encode()))
print(v);dump('tests/preference_audit.json',v)
