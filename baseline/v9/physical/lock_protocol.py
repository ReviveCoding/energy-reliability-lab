"""Create once, after debug. Existing locks cannot be replaced."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import hashlib,json,platform
from datetime import datetime,timezone
import numpy as np,pandas as pd,scipy
HERE=Path(__file__).resolve().parent
FILES=['core.py','run.py','test_invariants.py','protocol.json','lock_protocol.py',
       '../../v8/physical/core.py','../../v5/physical/core.py',
       '../../v4/physical/reference_v1.py','../../v4/physical/legacy_v3.py']
if __name__=='__main__':
    p=HERE/'protocol_lock.json'
    if p.exists():raise FileExistsError('Never overwrite final lock')
    result={'created_utc':datetime.now(timezone.utc).isoformat(),
            'runtime_versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},
            'files':{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in FILES}}
    p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
