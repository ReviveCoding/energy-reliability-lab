#!/usr/bin/env python3
"""Package committed v15 files for a new Windows worktree, with exact hashes.

This transport never packages prior baseline changes or uncommitted science.
The receiver independently verifies every byte and preserves all v14 branches.
"""
from pathlib import Path
import argparse, base64, hashlib, json, subprocess, zlib

ROOT=Path(__file__).resolve().parents[1]
BASE='a6b904746bf08c4fc7d56aacaeb01ade92a6a097'
REMOTE_BASE='21fe801328141e7773dd1309b9804a3fd19e5a72'

def git(repo,*args):
    return subprocess.check_output(['git','-C',str(repo),*args])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',choices=['common','device','market','signal','physical','twin'])
    ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();root=args.repo.resolve();project=args.project
    assert project and not git(root,'status','--porcelain'), 'Commit all intended source changes first'
    tracked=[s.decode() for s in git(root,'ls-files','-z').split(b'\0') if s]
    if project=='common':
        names=['.gitattributes','config/v15_seed_registry.json','config/v15_prior_evidence_snapshot.json',
               'config/v15_external_contract.json','config/v15_external_eligibility.json',
               'plans/v15-integration.md','v15/README.md','scripts/verify_v15_integrated.py',
               'scripts/verify_v15_windows.py']
    else:
        prefixes=(f'v15/{project}/',f'artifacts/v15/{project}/',f'plans/v15-{project}-')
        names=[s for s in tracked if s.startswith(prefixes)]
    assert set(names)<=set(tracked) and names
    entries={}
    for name in names:
        blob=git(root,'show','HEAD:'+name)
        assert (root/name).read_bytes()==blob,name
        entries[name]={'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'base64':base64.b64encode(blob).decode()}
    packet={'schema':15,'project':project,'remote_base':REMOTE_BASE,'local_prior_commit':BASE,
            'local_commit':git(root,'rev-parse','HEAD').decode().strip(),'files':entries}
    packed=zlib.compress(json.dumps(packet,separators=(',',':')).encode(),9)
    encoded=base64.b64encode(packed).decode();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    size=24000
    for start in range(0,len(encoded),size):(out/f'part_{start//size:03d}.b64').write_text(encoded[start:start+size])
    record={k:v for k,v in packet.items() if k!='files'}
    record.update(files={n:{k:v for k,v in row.items() if k!='base64'} for n,row in entries.items()},
                  packed_bytes=len(packed),packed_sha256=hashlib.sha256(packed).hexdigest(),
                  chunks=(len(encoded)+size-1)//size)
    out.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='files'}))

if __name__=='__main__':main()
