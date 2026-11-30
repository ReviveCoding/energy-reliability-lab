from __future__ import annotations
import json
from datetime import datetime,timezone
from pathlib import Path
from run import HERE,source_hashes,sha

if __name__=='__main__':
    path=HERE/'PROTOCOL_LOCK.json';assert not path.exists(),'Never overwrite an existing freeze'
    tests=HERE/'TEST_RESULTS.txt';debug=HERE/'debug_9910103'/'summary.json'
    assert tests.exists() and debug.exists()
    assert json.loads(debug.read_text())['status']=='passed'
    assert '\nOK\n' in tests.read_text()
    cfg=json.loads((HERE/'protocol.json').read_text())
    lock={'locked_utc':datetime.now(timezone.utc).isoformat(),'phase':'after invariant tests and debug, before final seeds',
          'protocol_sha256':sha(HERE/'protocol.json'),'source_sha256':source_hashes(),
          'debug_summary_sha256':sha(debug),'test_output_sha256':sha(tests),
          'debug_seeds':cfg['debug_seeds'],'final_seeds':cfg['final_seeds'],'final_seed_results_seen':False}
    path.write_text(json.dumps(lock,indent=2)+'\n');print(json.dumps(lock,indent=2))
