from __future__ import annotations
import json
from datetime import datetime,timezone
from run import HERE,source_hashes,sha


if __name__=='__main__':
    path=HERE/'PROTOCOL_LOCK.json'
    assert not path.exists(),'Never overwrite an existing protocol lock'
    test=HERE/'TEST_RESULTS.txt';debug=HERE/'debug_9914103'/'summary.json'
    assert '\nOK\n' in test.read_text()
    assert json.loads(debug.read_text())['status']=='passed'
    c=json.loads((HERE/'protocol.json').read_text())
    payload={'locked_utc':datetime.now(timezone.utc).isoformat(),
        'phase':'after debug and invariant tests, before fresh final seeds',
        'protocol_sha256':sha(HERE/'protocol.json'),'source_sha256':source_hashes(),
        'debug_summary_sha256':sha(debug),'test_output_sha256':sha(test),
        'debug_seeds':c['debug_seeds'],'final_seeds':c['final_seeds'],'final_seed_outcomes_seen':False}
    path.write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2))
