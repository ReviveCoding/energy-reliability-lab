#!/usr/bin/env python3
"""Verify complete project inventories without importing or running science."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json

ROOT=Path(__file__).resolve().parents[1]
def require(value,message):
    if not value:raise RuntimeError(message)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--projects',nargs='+',default=['device','market','signal','physical','twin'])
    args=ap.parse_args();records={}
    for project in args.projects:
        art=ROOT/'artifacts/v15'/project;p=art/'ARTIFACT_MANIFEST.json'
        source=json.loads(p.read_text(encoding='utf-8'));mapping={}
        items=source['files']
        if isinstance(items,dict):mapping.update(items)
        else:
            base=Path(source.get('path_base','.'))
            for row in items:
                name=(base/row['path']).as_posix();require(name not in mapping,'Duplicate manifest path '+name)
                mapping[name]=row
        for name,row in source.get('source_files',{}).items():
            require(name not in mapping,'Duplicate source manifest path '+name);mapping[name]=row
        checked={}
        for name,row in mapping.items():
            path=(ROOT/name).resolve();require(path.is_file(),'Missing inventory file '+name)
            require(path.is_relative_to(ROOT),'Manifest path escapes project repository '+name)
            size=path.stat().st_size;digest=sha(path)
            require(size==row['bytes'] and digest==row['sha256'],'Inventory checksum mismatch '+name)
            checked[name]={'bytes':size,'sha256':digest}
        actual={p.relative_to(ROOT).as_posix() for p in art.rglob('*') if p.is_file() and p.name!='ARTIFACT_MANIFEST.json'}
        declared={name for name in checked if name.startswith('artifacts/v15/'+project+'/')}
        require(actual==declared,'Artifact inventory is incomplete: '+project+str(sorted(actual-declared)))
        records[project]={'manifest_sha256':sha(p),'artifact_files':len(actual),
                          'artifact_bytes':sum(checked[n]['bytes'] for n in actual),'all_files':len(checked),
                          'manifest_itself_excluded':True,'complete_artifact_coverage':True,'files':checked}
    output=ROOT/'artifacts/v15/integration/ARTIFACT_VERIFICATION.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    result={'passed':True,'verified_utc':datetime.now(timezone.utc).isoformat(),'projects':records,
            'scope':'Every file in each completed project manifest and every raw project artifact, excluding the manifest itself',
            'experiments_rerun':False,'project_evidence_modified':False}
    output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({'passed':True,'projects':{k:{n:v for n,v in d.items() if n!='files'} for k,d in records.items()}},indent=2))
if __name__=='__main__':main()
