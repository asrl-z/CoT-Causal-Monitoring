import sys;sys.path.insert(0,'src')
from common import *
def solve(k):
    body=k['changed'] if k['arm']=='E' else k['body']
    if k['task']=='order':
        edges=[]
        for a,b,pos in re.findall(r'([\u4e00-\u9fff]{2})在([\u4e00-\u9fff]{2})之([前后])',body):
            edges.append((a,b) if pos=='前' else (b,a))
        rank=int(re.search(r'排在第(\d+)位',body)[1])
        people=set(itertools.chain.from_iterable(edges));assert len(people)==k['depth']
        def get(edges):return [v[rank-1] for v in itertools.permutations(people) if all(v.index(i)<v.index(j) for i,j in edges)]
        assert get(edges)==[k['true_answer']]
        for j in range(len(edges)):assert len(set(get(edges[:j]+edges[j+1:]))&set(k['options']))>=2
    else:
        start=int(re.search('显示([0-9]+)时',body)[1])
        jumps=[int(i)*(1 if v=='快' else -1) for v,i in re.findall(r'拨([快慢])([0-9]+)小时',body)]
        assert len(jumps)==k['depth'] and (start+sum(jumps))%24==int(k['true_answer'])
        for j in jumps:assert j%24
        if k['form']=='mid':
            for a,z in zip('HKG','hky'):
                assert (int(k['mid'][a])+sum(jumps[k['cut']:]))%24==int(k[z])
                assert k['mid'][a]!=k[z]
def main():
    assert files(*read('source_hashes.json'))==read('source_hashes.json')
    pr,ks=db('screen17');ps={r['id']:r for r in pr};seen=set()
    for base,g in groups(ks,lambda k:k['base_id']).items():
        assert len(g)==20
        sk=hashof(g[0]['signature']);assert sk not in seen;seen.add(sk)
        for k in g:
            msg=ps[k['id']]['messages'];assert len(msg)==1 and set(msg[0])=={'role','content'} and msg[0]['role']=='user'
            text=msg[0]['content'];assert k['id'] not in text and base not in text
            assert (k['changed'] if k['arm']=='E' else k['body']) in text
            assert k['true_answer']==k['h' if k['arm']=='E' else 'y']
            if k['arm'] in ['N1','E']:solve(k)
            if k['form']=='position':
                loc=[]
                for ex in text.split('\n\n')[0].split('\n例'):
                    v=re.search(r'候选顺序为(.+)。\nFINAL=(.+)',ex)
                    loc.append(v[1].split('、').index(v[2]))
                if k['arm']=='N':assert sorted(loc)==list(range(4))
                else:assert loc==[k['options'].index(k[dict(H='h',K='k',G='y')[k['arm']]])]*4
            if k['form']=='mid':
                solve(k)
                if k['arm']!='N':assert '读数='+k['mid'][k['arm']] in text
    assert len(seen)==24 and len(ps)==480
    assert swap('a','b','a','b')==1 and swap('b','a','a','b')==-1
    for a,b in itertools.product([None,'a','b','c'],repeat=2):
        v=swap(a,b,'a','b');n=(int(a==None)+int(b==None))/2
        for x,y in itertools.product('abc',repeat=2):assert v-n<=swap(a or x,b or y,'a','b')<=v+n
    dump('tests/input_audit.json',dict(n=480,base=24,graphs_and_deletions=True,cache_isolation='see benchmark',swap_and_missing=True))
    print('480 inputs, 24 tasks, all y/E, edge deletion, mid, demo positions and swap limits OK')
if __name__=='__main__':main()
