#!/usr/bin/env python3
"""Apply a hash-verified v15 packet only to new, authorized E: worktrees.

No old branch is checked out, moved, or rewritten. The original working tree
and every pre-v15 branch ref are compared with a stored before snapshot.
"""
from pathlib import Path, PurePosixPath
import argparse, base64, hashlib, json, subprocess, sys, zlib
from datetime import datetime,timezone

OLD=Path(r'E:\Project11\energy-v14')
INTEGRATION=Path(r'E:\Project11\energy-v15')
PARENT=Path(r'E:\Project11\energy-v15-worktrees')
STAGE=Path(r'E:\Project11\energy-v15-delivery\20261130')
PROJECTS=['device','market','signal','physical','twin']
if sys.flags.optimize:
    raise RuntimeError('Run without Python optimization; preservation assertions must remain active')

def sha(blob):return hashlib.sha256(blob).hexdigest()
def git(repo,*args,data=None):
    p=subprocess.run(['git','-c','safe.directory='+str(repo),'-c','core.autocrlf=false','-c','core.eol=lf',
                      '-C',str(repo),*args],input=data,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode:raise RuntimeError(str(args)+'\n'+p.stderr.decode(errors='replace'))
    return p.stdout
def dump(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n',encoding='utf-8')
def names(repo):return [n.decode() for n in git(repo,'ls-files','-z').split(b'\0') if n]
def blobs(repo,paths):
    data=git(repo,'cat-file','--batch',data=b''.join(('HEAD:'+n+'\n').encode() for n in paths));at=0
    result={}
    for name in paths:
        end=data.index(b'\n',at);header=data[at:end].split();assert header[1]==b'blob',name
        size=int(header[2]);result[name]=data[end+1:end+1+size];at=end+size+2
    return result
def refs():
    return {b.decode():h.decode() for h,b in (line.split() for line in git(OLD,'show-ref','--heads').splitlines())
            if not b.startswith(b'refs/heads/v15/')}
def old_snapshot():
    return {'head':git(OLD,'rev-parse','HEAD').decode().strip(),'branch':git(OLD,'branch','--show-current').decode().strip(),
            'status':git(OLD,'status','--porcelain').decode(),'refs':refs(),
            'files':{n:sha((OLD/n).read_bytes()) for n in names(OLD)}}
def verify_old():
    before=json.loads((STAGE/'V14_BEFORE.json').read_text(encoding='utf-8'))
    assert before==old_snapshot(),'Original v14 refs, status or bytes changed'
    return len(before['files'])
def frozen(repo):
    files=json.loads((repo/'config/frozen_files.json').read_text(encoding='utf-8'))
    assert len(files)==762
    for n,row in files.items():assert sha((repo/n).read_bytes())==row['sha256'],n
    return len(files)
def valid_path(name):
    p=PurePosixPath(name)
    assert not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name,name
def normalize_to_git(repo):
    # git's filesystem/stat cache on E: may report CRLF normalization changes.
    # Normalize only a newly-created worktree and only bytes whose CRLF form is
    # equivalent to its committed blob. Never touch the original v14 worktree.
    for n,blob in blobs(repo,names(repo)).items():
        p=repo/n;current=p.read_bytes()
        assert current==blob or current.replace(b'\r\n',b'\n')==blob,n
        if current!=blob:p.write_bytes(blob)
    git(repo,'add','--renormalize','--','.')
    assert not git(repo,'status','--porcelain')

def apply_packet(args):
    chunks=STAGE/args.packet
    parts=sorted(chunks.glob('part_*.b64'));assert len(parts)==args.chunks and args.chunks>0
    packed=base64.b64decode(''.join(p.read_text(encoding='utf-8') for p in parts),validate=True)
    assert sha(packed)==args.sha256,'Transport checksum failed'
    packet=json.loads(zlib.decompress(packed));assert packet['schema']==15
    project=packet['project'];assert project=='common' or project in PROJECTS
    if project=='common':
        assert not INTEGRATION.exists() and not PARENT.exists(),'v15 path already exists; inspect before resuming'
        assert git(OLD,'rev-parse','HEAD').decode().strip()==packet['remote_base']
        assert git(OLD,'branch','--show-current').decode().strip()=='v14/integration'
        assert not git(OLD,'status','--porcelain')
        assert not any(b.startswith(b'refs/heads/v15/') for b in git(OLD,'for-each-ref','--format=%(refname)','refs/heads').splitlines())
        STAGE.mkdir(parents=True,exist_ok=True);dump(STAGE/'V14_BEFORE.json',old_snapshot())
        git(OLD,'worktree','add','-b','v15/integration',str(INTEGRATION),packet['remote_base']);repo=INTEGRATION
        normalize_to_git(repo)
    else:
        verify_old();repo=PARENT/project
        common=json.loads((STAGE/'common_RECEIPT.json').read_text(encoding='utf-8'))['remote_commit']
        assert git(repo,'rev-parse','HEAD').decode().strip()==common,'Project already changed; inspect before resuming'
        assert git(repo,'branch','--show-current').decode().strip()=='v15/'+project
        assert not git(repo,'status','--porcelain')
    for n,row in packet['files'].items():
        valid_path(n)
        if project!='common':assert n.startswith((f'v15/{project}/',f'artifacts/v15/{project}/',f'plans/v15-{project}-')),n
        blob=base64.b64decode(row['base64'],validate=True)
        assert len(blob)==row['bytes'] and sha(blob)==row['sha256'],n
        path=repo/n
        if path.exists():
            assert project=='common' and n=='.gitattributes','Unexpected pre-existing destination '+n
            assert blob.startswith(path.read_bytes()),'Existing byte policy must remain a prefix'
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(blob)
    git(repo,'add','-f','--',*packet['files'])
    git(repo,'commit','-m','Record v15 '+project+' source and locked evidence from verified Linux commit '+packet['local_commit'][:12])
    committed=blobs(repo,list(packet['files']))
    for n,row in packet['files'].items():
        assert sha((repo/n).read_bytes())==row['sha256'] and sha(committed[n])==row['sha256'],n
    assert not git(repo,'status','--porcelain')
    head=git(repo,'rev-parse','HEAD').decode().strip()
    if project=='common':
        PARENT.mkdir()
        for pr in PROJECTS:
            git(INTEGRATION,'worktree','add','-b','v15/'+pr,str(PARENT/pr),head);normalize_to_git(PARENT/pr)
    prior_count=verify_old();baseline=frozen(repo)
    record={'passed':True,'project':project,'local_commit':packet['local_commit'],'remote_commit':head,
            'branch':'v15/integration' if project=='common' else 'v15/'+project,'worktree':str(repo),
            'packet_sha256':args.sha256,'files':{n:{k:v for k,v in r.items() if k!='base64'} for n,r in packet['files'].items()},
            'frozen_baseline_files':baseline,'old_worktree_files_unchanged':prior_count,'all_old_branch_refs_unchanged':True,
            'source_and_compact_evidence_only':True,'raw_evidence_location':'Separate complete v15 result archives',
            'completed_utc':datetime.now(timezone.utc).isoformat()}
    dump(STAGE/(project+'_RECEIPT.json'),record)
    print(json.dumps({k:v for k,v in record.items() if k!='files'}),flush=True)

def integrate():
    verify_old();assert not git(INTEGRATION,'status','--porcelain')
    assert git(INTEGRATION,'branch','--show-current').decode().strip()=='v15/integration'
    records={}
    for project in PROJECTS:
        row=json.loads((STAGE/(project+'_RECEIPT.json')).read_text(encoding='utf-8'))
        assert git(INTEGRATION,'rev-parse','v15/'+project).decode().strip()==row['remote_commit']
        git(INTEGRATION,'merge','--no-ff','v15/'+project,'-m','Integrate v15 '+project+' locked final implementation')
        for n,v in row['files'].items():assert sha((INTEGRATION/n).read_bytes())==v['sha256'],n
        assert not git(INTEGRATION,'status','--porcelain')
        records[project]={'local_commit':row['local_commit'],'remote_commit':row['remote_commit'],'files':len(row['files'])}
    prior_count=verify_old();frozen_count=frozen(INTEGRATION)
    record={'passed':True,'integration_commit':git(INTEGRATION,'rev-parse','HEAD').decode().strip(),
            'worktree':str(INTEGRATION),'branch':'v15/integration','projects':records,
            'frozen_baseline_files':frozen_count,'old_worktree_files_unchanged':prior_count,
            'all_old_branch_refs_unchanged':True,'raw_evidence_location':'Complete separately delivered archives',
            'completed_utc':datetime.now(timezone.utc).isoformat()}
    dump(STAGE/'WINDOWS_BRANCH_INTEGRATION.json',record);print(json.dumps(record),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--packet');ap.add_argument('--chunks',type=int);ap.add_argument('--sha256')
    ap.add_argument('--integrate',action='store_true');args=ap.parse_args()
    if args.integrate:integrate()
    else:apply_packet(args)
