"""Read-only SHA-256 verification of the delivered reproduction bundle."""
from pathlib import Path
import hashlib,json

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[1]
manifest=json.loads((HERE/'BUNDLE_MANIFEST.json').read_text())
missing=[];changed=[]
for name,record in manifest['entries'].items():
    path=LAB/name
    if not path.is_file():missing.append(name);continue
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    if path.stat().st_size!=record['bytes'] or h.hexdigest()!=record['sha256']:changed.append(name)
result={'checked':len(manifest['entries']),'missing':missing,'changed':changed,
        'passed':not missing and not changed}
print(json.dumps(result,indent=2))
if not result['passed']:raise SystemExit(1)
