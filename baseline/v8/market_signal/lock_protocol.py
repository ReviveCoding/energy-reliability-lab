#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path(__file__).resolve().parent;LAB=ROOT.parents[1]
if (ROOT/'protocol_lock.json').exists():raise SystemExit('Existing final lock must not be overwritten')
parent=json.loads((LAB/'v6/market_signal/protocol_lock.json').read_text())['sha256']
files=[LAB/name for name in parent]
files.extend(ROOT/name for name in ('common.py','market.py','offline.py','sentinel.py','run.py','test_methods.py','config.json','PROTOCOL.md','lock_protocol.py','primary_analysis.py','verify_results.py'))
sha={str(p.relative_to(LAB)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}
(ROOT/'protocol_lock.json').write_text(json.dumps(dict(sha256=sha,locked_before_final_seeds=True,
    locked_at_utc=datetime.now(timezone.utc).isoformat(),final_seeds=json.loads((ROOT/'config.json').read_text())['seeds']),indent=2)+'\n')
print(json.dumps(dict(files=len(sha),locked=True)))
