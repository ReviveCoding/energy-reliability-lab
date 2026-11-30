"""Development-only creation of the protocol hash lock; never run after final results."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

HERE = Path(__file__).resolve().parent
FILES = ['protocol.json', 'core.py', 'run.py', 'test_invariants.py', 'lock_protocol.py',
         '../../v5/physical/core.py', '../../v4/physical/reference_v1.py', '../../v4/physical/legacy_v3.py']

if __name__ == '__main__':
    records = {rel: hashlib.sha256((HERE/rel).read_bytes()).hexdigest() for rel in FILES}
    (HERE/'protocol_lock.json').write_text(json.dumps({'version': 'physical-v6',
        'created_utc': datetime.now(timezone.utc).isoformat(), 'files': records}, indent=2)+'\n')
    print(json.dumps(records, indent=2))
