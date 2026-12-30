"""Create a post-run integrity manifest, or verify it without rewriting any input."""
from pathlib import Path
import hashlib,sys,json
root=Path.cwd().resolve()
assert root.name=='Round2' and root==Path(__file__).resolve().parents[1]
out=Path('reports/artifacts.json')
def hashfile(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def files():
    return sorted([f for f in Path('.').rglob('*') if f.is_file() and f!=out and '__pycache__' not in f.parts and '.git' not in f.parts and f.name not in {'verified.json','STATE.md'}])
def run():
    if sys.argv[1:]==['record']:
        assert not out.exists(),'do not replace an existing research snapshot'
        data={f.as_posix():dict(sha256=hashfile(f),bytes=f.stat().st_size) for f in files()}
        out.write_text(json.dumps(dict(kind='post-run integrity only',files=data),indent=1,ensure_ascii=False),encoding='utf8')
    else:
        assert not sys.argv[1:]
        data=json.loads(out.read_text(encoding='utf8'))['files']
    missing=[p for p,x in data.items() if not Path(p).exists() or hashfile(Path(p))!=x['sha256']]
    if missing:raise ValueError(missing)
    print(len(data),'files verified',sum(x['bytes'] for x in data.values()),'bytes')
if __name__=='__main__':run()
