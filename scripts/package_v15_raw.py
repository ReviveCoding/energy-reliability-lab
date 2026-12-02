#!/usr/bin/env python3
"""Package complete immutable raw evidence into independently extractable ZIPs.

Every ZIP shares the energy-v15/ root. Archives are verified by reading every
member back and comparing SHA256, not by filenames or CRC alone.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,hashlib,json,zipfile

ROOT=Path(__file__).resolve().parents[1]
def require(value,message):
    if not value:raise RuntimeError(message)
def digest_stream(stream):
    h=hashlib.sha256()
    for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def sha(path):
    with path.open('rb') as stream:return digest_stream(stream)
def files(project):
    art=ROOT/'artifacts/v15'/project
    require((art/'ARTIFACT_MANIFEST.json').is_file(),'Project not finalized: '+project)
    return sorted(p for p in art.rglob('*') if p.is_file())
def split(paths,limit):
    result=[];part=[];size=0
    for p in paths:
        n=p.stat().st_size;require(n<=limit,'Individual file too large '+str(p))
        if part and size+n>limit:result.append(part);part=[];size=0
        part.append(p);size+=n
    if part:result.append(part)
    return result
def package(paths,name,out):
    path=out/(name+'.zip');receipt=out/(name+'_Archive_Verification.json')
    require(not path.exists() and not receipt.exists(),'Archive already exists; do not overwrite '+name)
    inventory={('energy-v15/'+p.relative_to(ROOT).as_posix()):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in paths}
    require(len(inventory)==len(paths),'Duplicate archive path')
    marker='delivery_inventories/'+name+'_CONTENTS.json'
    contents=json.dumps({'archive':path.name,'scope':'Full raw and derived files; source project manifests retained',
                         'files':inventory},indent=2,sort_keys=True).encode()+b'\n'
    temporary=path.with_suffix('.zip.partial')
    require(not temporary.exists(),'Partial archive exists; inspect before retry')
    with zipfile.ZipFile(temporary,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in paths:
            arc='energy-v15/'+p.relative_to(ROOT).as_posix()
            compression=zipfile.ZIP_STORED if p.suffix in ['.npz','.gz','.joblib','.zip'] else zipfile.ZIP_DEFLATED
            z.write(p,arc,compress_type=compression)
        z.writestr(marker,contents)
    with zipfile.ZipFile(temporary) as z:
        require(set(z.namelist())==set(inventory)|{marker} and len(z.namelist())==len(inventory)+1,'Archive member mismatch')
        for name,row in inventory.items():
            require(z.getinfo(name).file_size==row['bytes'],'Archive size mismatch '+name)
            with z.open(name) as f:require(digest_stream(f)==row['sha256'],'Archive byte mismatch '+name)
        require(z.read(marker)==contents,'Embedded inventory changed')
    require(temporary.stat().st_size<500_000_000,'Archive exceeds delivery size contract')
    temporary.rename(path)
    row={'file_name':path.name,'bytes':path.stat().st_size,'sha256':sha(path),'project_evidence_files':len(inventory),
         'uncompressed_evidence_bytes':sum(r['bytes'] for r in inventory.values()),'complete_member_hash_verification':True,
         'verified_utc':datetime.now(timezone.utc).isoformat(),'files':inventory,'embedded_inventory':marker}
    receipt.write_text(json.dumps(row,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in row.items() if k!='files'}),flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--groups',nargs='+',choices=['device_signal_physical','twin','market'],required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    for group in args.groups:
        if group=='device_signal_physical':
            package(sum([files(p) for p in ['device','signal','physical']],[]),'ENERGY_v15_Device_Signal_Physical_Raw',out)
        elif group=='twin':
            final_root = ROOT / 'artifacts/v15/twin/final'
            final = []
            context = []
            for path in files('twin'):
                if path.is_relative_to(final_root):
                    final.append(path)
                else:
                    context.append(path)
            package(context,'ENERGY_v15_Twin_Development_Selection_Context',out)
            package(final,'ENERGY_v15_Twin_Final_Raw',out)
        else:
            parts=split(files('market'),430_000_000)
            for i,part in enumerate(parts,1):package(part,f'ENERGY_v15_Market_Raw_{i:02d}_of_{len(parts):02d}',out)
if __name__=='__main__':main()
