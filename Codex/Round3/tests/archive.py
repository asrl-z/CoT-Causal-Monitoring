"""Check publication integrity without loading models or updating derived measurements."""
import sys;sys.path.insert(0,'src')
from common import *
from urllib.parse import unquote
manifest=Path('reports/artifacts.json')
def check():
    source=read('source_hashes.json')
    assert files(*source)==source
    for f in ['README.md','STATE.md','HYPOTHESES.md','reports/FINDINGS.md','reports/TABLES.md','reports/data_notes.md','reports/sources.md']:
        q=Path(f);text=q.read_text(encoding='utf-8-sig')
        assert '@@PRIMARY@@' not in text
        for link in re.findall(r'\]\(([^)]+)\)',text):
            if link.startswith(('https://','http://','#')):continue
            assert (q.parent/unquote(link)).exists(),(f,link)
    stats=read('reports/validation.json');assert len(stats['runs'])==18
    end=read('reports/endcheck.json');assert end['verification']=='passed'
    assert end['totals']==stats['totals']==read('reports/timing.json')['generation']
    for n,v in stats['runs'].items():
        assert len(list((root(n)/'batches').glob('*.json')))==v['batches']
        assert len(read(root(n)/'order.json'))==v['n']
    for n in end['review']:
        p=root(n)
        seen=read(p/'assistant_spot.json');pool=read(p/'masked_spot.json')
        assert len(seen)==2 and set(seen)=={u['tag'] for u in pool[:2]}
        assert all(0<u['pi']<=1 for u in seen.values())
    for n in ['replay17','replayOrder','replayClock']:
        s=read(root(n)/'summary.json');rows=read(root(n)/'checks.json')
        assert s['n']==len(rows) and s['match']==avg(x['same'] for x in rows) and s['match']>=.95
    assert all(x['shape_ok'] and x['regroup_ok'] for x in read(root('firstToken')/'rows.json'))
    assert read(root('clockConfirm')/'clock_family.json')['replicated']
    assert not read(root('confirm17')/'confirm.json')['replicated']
    assert not any(read(root(n)/'size.json')['replicated'] for n in ('order06','clock06'))
    assert all(read(root('exEval')/'diagnostic.json')['strict_'+k+'_tool_all']['passes'] for k in ('summary','minutes'))
    assert len(list(Path('runs').glob('*/plan.md')))==37
    assert not list(Path('runs').rglob('*.tmp'))
    for q in Path('src').glob('*.py'):compile(q.read_text(encoding='utf-8-sig'),str(q),'exec')
    print('verified inputs, tables, relative links, stop decisions, replays, blinded checks')
def archive():
    check()
    if sys.argv[1]=='verify':
        expected=read(manifest)['sha256'];actual=files(*expected)
        assert expected==actual,[p for p,h in expected.items() if h!=actual[p]]
        print('matched',len(actual),'SHA256 digests')
    elif sys.argv[1]=='seal':
        assert not manifest.exists()
        items=[q for q in sorted(Path('.').rglob('*')) if q.is_file() and q!=manifest and not any(s.startswith('.') or s=='__pycache__' for s in q.parts)]
        dump(manifest,dict(created=now(),bytes=sum(q.stat().st_size for q in items),sha256={q.as_posix():hashof(q.read_bytes()) for q in items}))
        print('sealed',len(items))
if __name__=='__main__':archive()
