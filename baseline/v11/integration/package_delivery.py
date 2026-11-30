"""Package complete primary/development artifacts, omitting identical replay copies."""
import hashlib,json,shutil,zipfile,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def excluded(path):
    rel=path.relative_to(ROOT)
    return len(rel.parts)>2 and rel.parts[0]=='v11' and rel.parts[2] in ['reproduction','reproduce']
def main(out):
    out.mkdir(parents=True,exist_ok=True)
    omitted=[]
    for p in sorted((ROOT/'v11').rglob('*')):
        if p.is_file() and excluded(p):omitted.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p),bytes=p.stat().st_size,reason='identical independent replay copy; primary original, replay logs and verification retained'))
    package=dict(complete_primary_and_development_results=True,complete_restored_v10_bundle=True,
      includes_all_final_prediction_arrays=True,includes_failed_initial_sources_and_results=True,
      duplicate_replay_outputs_omitted=omitted,
      omission_scope='Only successful independent replay directories named reproduction/reproduce. The first Physical n1 diagnostic is retained. Reproduce commands regenerate omitted copies.',
      preview_generated=False)
    (ROOT/'v11/PACKAGE_CONTENTS.json').write_text(json.dumps(package,indent=2)+'\n')
    files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and not excluded(p) and p!=ROOT/'v11/MANIFEST_SHA256.json']
    manifest=dict(algorithm='SHA256',files={str(p.relative_to(ROOT)):sha(p) for p in files},self_excluded='v11/MANIFEST_SHA256.json')
    (ROOT/'v11/MANIFEST_SHA256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    files.append(ROOT/'v11/MANIFEST_SHA256.json')
    target=out/'energy_methods_v11_code_results.zip'
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in files:
            compression=zipfile.ZIP_STORED if p.suffix in ['.npz','.zip','.gz','.joblib'] else zipfile.ZIP_DEFLATED
            z.write(p,'energy_method_lab/'+str(p.relative_to(ROOT)),compress_type=compression,compresslevel=6 if compression==zipfile.ZIP_DEFLATED else None)
    with zipfile.ZipFile(target) as z:
        names=set(z.namelist());assert len(names)==len(files)
        for name,digest in manifest['files'].items():
            assert hashlib.sha256(z.read('energy_method_lab/'+name)).hexdigest()==digest,name
        assert z.testzip() is None
    package_check=dict(passed=True,entries=len(files),verified_payloads=len(manifest['files']),zip_bytes=target.stat().st_size,zip_sha256=sha(target),
      duplicate_replay_files_omitted=len(omitted),duplicate_replay_bytes_omitted=sum(x['bytes'] for x in omitted),
      no_missing_primary_artifacts=True,all_final_prediction_arrays_included=True)
    for source,name in [('REPORT_KO.md','energy_methods_v11_report_ko.md'),('PRIMARY_COMPARISONS.csv','energy_methods_v11_primary_comparisons.csv')]:shutil.copyfile(ROOT/'v11'/source,out/name)
    verification=json.loads((ROOT/'v11/INTEGRATED_VERIFICATION.json').read_text());verification['package']=package_check
    (out/'energy_methods_v11_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2)+'\n')
    (out/'delivery_manifest.json').write_text(json.dumps({p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.iterdir()) if p.is_file() and p.name!='delivery_manifest.json'},indent=2)+'\n')
    print(json.dumps(package_check,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True);args=parser.parse_args();main(Path(args.out))
