#!/usr/bin/env python3
"""Commit verified integration support files without touching scientific files."""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import hashlib,importlib.util,json,subprocess,sys

ROOT=Path(r'E:\Project11\energy-v15')
STAGE=Path(r'E:\Project11\energy-v15-delivery\20261130')
def require(value,message):
    if not value:raise RuntimeError(message)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def git(*args):
    p=subprocess.run(['git','-c','safe.directory='+str(ROOT),'-c','maintenance.auto=false','-c','gc.auto=0',
                      '-c','core.autocrlf=false','-c','core.eol=lf','-C',str(ROOT),*args],capture_output=True,text=True)
    require(p.returncode==0,str(args)+'\n'+p.stderr)
    return p.stdout.strip()
spec=importlib.util.spec_from_file_location('prior_check',STAGE/'apply_v15_remote_packet.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
expected=json.loads((STAGE/'SUPPORT_EXPECTED.json').read_text(encoding='utf-8'))
require(git('branch','--show-current')=='v15/integration','Wrong integration branch')
require(git('rev-parse','HEAD')==expected['remote_parent'],'Remote integration changed before support delivery')
for name,digest in expected['files'].items():
    p=PurePosixPath(name);require(not p.is_absolute() and '..' not in p.parts,'Invalid support path')
    allowed=(name=='.gitattributes' or name=='v15/REPRODUCE.md' or name.startswith('docs/V15_') or
             name.startswith('portability/v15/') or (name.startswith('scripts/') and 'v15' in name and name.endswith('.py')))
    require(allowed,'Scientific path cannot be changed by support delivery '+name)
    require(sha(ROOT/name)==digest,'Support byte mismatch '+name)
git('add','--',*expected['files'])
git('commit','-m','Complete v15 research handoff, reproduction guidance and verified portability support')
require(git('status','--porcelain')=='','Integration worktree not clean')
projects={}
for project in ['device','market','signal','physical','twin']:
    receipt=json.loads((STAGE/(project+'_RECEIPT.json')).read_text(encoding='utf-8'))
    require(git('rev-parse','v15/'+project)==receipt['remote_commit'],'Scientific project branch moved')
    for name,row in receipt['files'].items():
        require(sha(ROOT/name)==row['sha256'],'Integrated scientific byte mismatch '+name)
        require(sha(Path(r'E:\Project11\energy-v15-worktrees')/project/name)==row['sha256'],'Project source byte mismatch '+name)
    projects[project]={'linux_commit':receipt['local_commit'],'windows_commit':receipt['remote_commit'],'files_checked':len(receipt['files'])}
old_count=prior.verify_old()
fsck=git('fsck','--connectivity-only','--no-dangling')
record={'passed':True,'completed_utc':datetime.now(timezone.utc).isoformat(),
        'integration_commit':git('rev-parse','HEAD'),'parent_integration_commit':expected['remote_parent'],
        'linux_support_commit':expected['linux_commit'],'support_files':expected['files'],'projects':projects,
        'prior_tracked_files_unchanged':old_count,'prior_branch_refs_unchanged':True,'git_connectivity_passed':True,
        'git_connectivity_output':fsck,'automatic_maintenance_scope':'Disabled only for these commands; no persistent Git configuration changed',
        'maintenance_observation':'Earlier automatic geometric-repack reported a multi-pack-index permission warning; commit succeeded and read-only connectivity verification passed',
        'raw_evidence':'Complete separately delivered raw ZIPs; not copied into these Windows worktrees',
        'windows_contract_receipt':'portability_v2/WINDOWS_PORTABILITY_VERIFICATION.json',
        'initial_windows_contract_receipt':'portability/WINDOWS_PORTABILITY_VERIFICATION.json'}
(STAGE/'WINDOWS_FINAL_DELIVERY.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in record.items() if k not in ['support_files','projects']},indent=2),flush=True)
