"""Freeze only after debug; refuse to replace an existing final lock."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import numpy as np
import scipy
import pandas as pd

HERE = Path(__file__).resolve().parent
FILES = ['protocol.json', 'core.py', 'run.py', 'test_invariants.py', 'lock_protocol.py',
         '../../v5/physical/core.py', '../../v4/physical/reference_v1.py', '../../v4/physical/legacy_v3.py']

if __name__ == '__main__':
    destination = HERE/'protocol_lock.json'
    if destination.exists(): raise FileExistsError('Existing final protocol lock cannot be replaced')
    lock = {'version': 'physical-v8', 'created_utc': datetime.now(timezone.utc).isoformat(),
            'runtime_versions': {'python': platform.python_version(), 'numpy': np.__version__,
                                 'scipy': scipy.__version__, 'pandas': pd.__version__},
            'files': {rel: hashlib.sha256((HERE/rel).read_bytes()).hexdigest() for rel in FILES}}
    destination.write_text(json.dumps(lock, indent=2)+'\n')
    print(json.dumps(lock, indent=2))
