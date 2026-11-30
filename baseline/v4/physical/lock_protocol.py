"""Lock protocol and executable sources before invariant tests and main outcomes."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FILES=['core.py','run.py','test_invariants.py','verify_results.py','legacy_v3.py','reference_v1.py','lock_protocol.py']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
target=HERE/'protocol_lock.json'
if target.exists():raise FileExistsError('Existing lock must not be silently overwritten')
value={'locked_at_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(HERE/'protocol.json'),
       'source_sha256':{name:sha(HERE/name) for name in FILES},'main_outcomes_seen':False,
       'copied_immutable_sources':{'legacy_v3.py':'v3/physical/core.py','reference_v1.py':'v3/physical/reference_v1.py'}}
target.write_text(json.dumps(value,indent=2))
print(json.dumps(value,indent=2))
