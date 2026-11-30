#!/usr/bin/env python3
"""Package the full archival research checkout, including its historical branches.

This utility requires the complete research archive. The publication snapshot uses
GitHub source archives and separately inventoried evidence bundles.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,subprocess,zipfile

ROOT=Path(__file__).resolve().parents[1]
PROJECTS=['device','market','signal','physical','twin']
def require(value,message):
    if not value:raise RuntimeError(message)
def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args])
def digest(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def sha(p):
    with p.open('rb') as f:return digest(f)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve()
    require(not git('status','--porcelain'),'Final source tree must be committed and clean')
    for name in ['INTEGRATED_VERIFICATION.json','ARTIFACT_VERIFICATION.json','RAW_ARCHIVE_COVERAGE.json']:
        doc=json.loads((ROOT/'artifacts/v15/integration'/name).read_text())
        require(doc.get('passed',doc.get('verification_passed',False)),name+' not passed')
    windows=json.loads((ROOT/'artifacts/v15/integration/windows/portability_v2/WINDOWS_PORTABILITY_VERIFICATION.json').read_text())
    require(windows['windows_portability_verified'],'Windows amended-contract verification not complete')
    branches=['main']+['v14/'+p for p in ['integration']+PROJECTS]+['v15/'+p for p in ['integration']+PROJECTS]
    branch_heads={b:git('rev-parse',b).decode().strip() for b in branches}
    bundle=out/'ENERGY_v15_all_branches.bundle';require(not bundle.exists(),'Bundle already exists')
    # Branch names such as v14/device are also source-directory paths.
    refs=['refs/heads/'+branch for branch in branches]
    subprocess.run(['git','-C',str(ROOT),'bundle','create',str(bundle),*refs],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    check=subprocess.run(['git','-C',str(ROOT),'bundle','verify',str(bundle)],check=True,capture_output=True,text=True)
    names=[p.decode() for p in git('ls-files','-z').split(b'\0') if p]
    tracked={('energy-v15/'+name):(ROOT/name) for name in names}
    process=subprocess.run(['git','-C',str(ROOT),'cat-file','--batch'],input=b''.join(('HEAD:'+n+'\n').encode() for n in names),capture_output=True,check=True)
    pos=0;eol_exceptions=[]
    for name in names:
        end=process.stdout.index(b'\n',pos);header=process.stdout[pos:end].split();require(header[1]==b'blob','Non-file tracked source '+name)
        size=int(header[2]);blob=process.stdout[end+1:end+1+size];pos=end+size+2
        working=(ROOT/name).read_bytes()
        if working!=blob:
            attrs=git('check-attr','text','eol','--',name).decode()
            require(Path(name).suffix.lower()=='.cmd' and working.replace(b'\r\n',b'\n')==blob and
                    'text: set' in attrs and 'eol: crlf' in attrs,'Unexpected source/index byte difference '+name)
            eol_exceptions.append({'path':name,'reason':'Existing Git policy requires CRLF working-tree bytes and LF index bytes',
                                   'working_sha256':hashlib.sha256(working).hexdigest(),'index_sha256':hashlib.sha256(blob).hexdigest()})
    external=ROOT.parent/'external_opsd'
    require(external.is_dir(),'Official external source missing')
    tracked.update({('external_opsd/'+p.relative_to(external).as_posix()):p for p in external.rglob('*') if p.is_file()})
    tracked['history/ENERGY_v15_all_branches.bundle']=bundle
    inventory={name:{'bytes':p.stat().st_size,'sha256':sha(p)} for name,p in sorted(tracked.items())}
    marker='delivery_inventories/ENERGY_v15_SOURCE_CONTENTS.json'
    contents=json.dumps({'integration_commit':branch_heads['v15/integration'],'branch_heads':branch_heads,'files':inventory,
                         'git_bundle_verify':check.stdout+check.stderr,'working_tree_git_eol_exceptions':eol_exceptions,
                         'raw_evidence':'Eight separate raw ZIPs complete energy-v15/artifacts/v15/'},indent=2,sort_keys=True).encode()+b'\n'
    archive=out/'ENERGY_v15_Source_Branches.zip';require(not archive.exists(),'Source archive already exists')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for name,p in sorted(tracked.items()):
            z.write(p,name,compress_type=zipfile.ZIP_STORED if p.suffix in ['.bundle','.npz','.gz','.joblib'] else zipfile.ZIP_DEFLATED)
        z.writestr(marker,contents)
    with zipfile.ZipFile(archive) as z:
        require(set(z.namelist())==set(inventory)|{marker} and len(z.namelist())==len(inventory)+1,'Source archive member mismatch')
        for name,row in inventory.items():
            require(z.getinfo(name).file_size==row['bytes'],'Source archive size mismatch '+name)
            with z.open(name) as f:require(digest(f)==row['sha256'],'Source archive content mismatch '+name)
        require(z.read(marker)==contents,'Source inventory altered')
    receipt={'file_name':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),'files':inventory,
             'branch_heads':branch_heads,'complete_member_hash_verification':True,'verified_utc':datetime.now(timezone.utc).isoformat(),
             'git_bundle_sha256':sha(bundle),'git_bundle_verify':check.stdout+check.stderr,
             'working_tree_git_eol_exceptions':eol_exceptions}
    (out/'ENERGY_v15_Source_Archive_Verification.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['files','branch_heads','git_bundle_verify']},indent=2))
if __name__=='__main__':main()
