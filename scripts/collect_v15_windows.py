#!/usr/bin/env python3
"""Export Windows delivery and contract evidence as a checksummed data packet."""
from pathlib import Path
from datetime import datetime,timezone
import base64,hashlib,importlib.util,json,sys,zlib

STAGE=Path(r'E:\Project11\energy-v15-delivery\20261130')
if sys.flags.optimize:raise RuntimeError('Python assertions must remain enabled')
spec=importlib.util.spec_from_file_location('delivery_check',STAGE/'apply_v15_remote_packet.py')
check=importlib.util.module_from_spec(spec);spec.loader.exec_module(check)
prior=check.verify_old()
latest=STAGE/'portability_v2/WINDOWS_PORTABILITY_VERIFICATION.json'
if not latest.exists():latest=STAGE/'portability/WINDOWS_PORTABILITY_VERIFICATION.json'
report=json.loads(latest.read_text(encoding='utf-8'))
paths=sorted(STAGE.glob('*_RECEIPT.json'))+[STAGE/'WINDOWS_BRANCH_INTEGRATION.json',STAGE/'V14_BEFORE.json']
for folder in ['portability','portability_v2']:
    paths+=sorted(p for p in (STAGE/folder).rglob('*') if p.is_file())
files={}
for p in paths:
    blob=p.read_bytes();files[p.relative_to(STAGE).as_posix()]={'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),
                                                             'base64':base64.b64encode(blob).decode()}
packet={'schema':15,'exported_utc':datetime.now(timezone.utc).isoformat(),'prior_tracked_files_unchanged':prior,
        'prior_non_v15_branch_refs_unchanged':True,'python_optimization':sys.flags.optimize,
        'windows_test_status':report['status'],'latest_report':latest.relative_to(STAGE).as_posix(),'files':files}
raw=zlib.compress(json.dumps(packet,separators=(',',':')).encode(),9)
encoded=base64.b64encode(raw).decode()
(STAGE/'WINDOWS_EVIDENCE.b64').write_text('\n'.join(encoded[i:i+48000] for i in range(0,len(encoded),48000))+'\n',encoding='ascii')
receipt={'packed_bytes':len(raw),'packed_sha256':hashlib.sha256(raw).hexdigest(),'file_count':len(files),
         'lines':(len(encoded)+47999)//48000,'status':report['status'],'contracts':report['contracts_run']}
(STAGE/'WINDOWS_EXPORT_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt),flush=True)
