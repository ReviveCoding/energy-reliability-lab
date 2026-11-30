"""Verify the packaged source/data/results against its content manifest."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def main():
    doc=json.loads((ROOT/'v11/MANIFEST_SHA256.json').read_text());missing=[];changed=[]
    for name,expected in doc['files'].items():
        path=ROOT/name
        if not path.is_file():missing.append(name)
        elif hashlib.sha256(path.read_bytes()).hexdigest()!=expected:changed.append(name)
    result=dict(passed=not missing and not changed,checked=len(doc['files']),missing=missing,changed=changed)
    print(json.dumps(result));return result
if __name__=='__main__':
    if not main()['passed']:raise SystemExit(1)
