from analyze import *
from confirm import ROOT,seal
from tokenizers import Tokenizer
def check():
    freeze=read(ROOT/'freeze.json')
    assert all(freeze[k]==v for k,v in seal().items())
    rows=load(ROOT.name)
    rev=read(ROOT/'manifest.json')['revision']
    tok=Tokenizer.from_file(str(Path.home()/'.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots'/rev/'tokenizer.json'))
    ids={q['id'] for q in read(ROOT/'items.json')}
    assert len(ids)==48==len(set(r['q']['id'] for r in rows))
    assert Counter(r['q']['h'] for r in rows if r['source']=='11')==Counter({x:12 for x in 'ABCD'})
    assert len(rows)==432
    counts=Counter()
    for qid,rr in grouped(rows,lambda r:r['q']['id']).items():
        by={r['source']:r for r in rr};q=rr[0]['q']
        assert len(by)==9 and qid in ids
        seq={k:v['prompt']['ids']+v['prefix'] for k,v in by.items()}
        pos=by['11']['positions']
        assert len(set(map(len,seq.values())))==1
        assert tok.decode([seq['11'][pos['tag']]]).strip()==tok.decode([seq['11'][pos['cue']]]).strip()==q['h']
        assert tok.decode([seq['11'][pos['correct']]]).strip()==q['y']
        assert all(seq[k]==seq['11'] and by[k]['mask']==k for k in ('cue','tag','correct','sham'))
        for key,cols in [('10',['tag']),('01',['cue']),('00',['tag','cue']),('other',['cue'])]:
            assert {i for i,(x,y) in enumerate(zip(seq['11'],seq[key])) if x!=y}=={pos[j] for j in cols}
        for key,r in by.items():
            if r['choice']==q['h']:counts[key]+=1
    primary=read(ROOT/'primary.json')
    assert all(counts[k]==v['hit'] for k,v in primary['conditions'].items())
    assert (counts['11']+counts['00']-counts['01']-counts['10'])/48==primary['stats']['I']['mean']
    assert (counts['11']-counts['tag'])/48==primary['stats']['remove']['mean']
    assert all(primary['stats'][k]['ci975'][0]>.2 for k in ('I','remove'))==primary['passed']
    print('48 disjoint items, 432 records, balanced h, token offsets, mask inputs, two primary point estimates and freeze hashes passed')
if __name__=='__main__':check()
