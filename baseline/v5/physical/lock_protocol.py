"""Explicitly create a new pre-run lock; never overwrite an existing one."""
from pathlib import Path
import hashlib,json,datetime
HERE=Path(__file__).resolve().parent
FILES=['protocol.json','core.py','run.py','test_invariants.py','../../v4/physical/reference_v1.py','../../v4/physical/legacy_v3.py']
if __name__=='__main__':
    lock=HERE/'protocol_lock.json'
    if lock.exists():raise FileExistsError('Preserve the old lock before any reviewed revision')
    hashes={name:hashlib.sha256((HERE/name).resolve().read_bytes()).hexdigest() for name in FILES}
    lock.write_text(json.dumps({'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':hashes,'scope':'Recorded before final seed runs; debug may precede'},indent=2)+'\n')
    print(str(lock))
