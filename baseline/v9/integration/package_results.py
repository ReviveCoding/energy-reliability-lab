"""Package the already completed and verified lab; never launch an experiment."""
from pathlib import Path
import json,hashlib,zipfile,shutil

V9=Path(__file__).resolve().parents[1]
LAB=V9.parent
WORKSPACE=LAB.parents[1]
OUT=WORKSPACE/'deliverables'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    v=json.loads((V9/'VERIFICATION.json').read_text())
    assert v['status']=='passed' and v['parent_integrity']['all_parent_bytes_preserved']
    manifest=V9/'FILE_MANIFEST.json'
    files=sorted(p for p in LAB.rglob('*') if p.is_file() and p!=manifest)
    records={str(p.relative_to(LAB)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files}
    manifest.write_text(json.dumps({'algorithm':'SHA256','manifest_excludes_itself':True,
        'files':records},ensure_ascii=False,indent=2)+'\n')
    files.append(manifest);files.sort()
    archive=OUT/'energy_methods_v9_code_results.zip'
    assert not archive.exists(),'Do not overwrite a previously delivered package'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        z.write(V9/'README.md','README_V9.md')
        for p in files:z.write(p,'energy_method_lab/'+str(p.relative_to(LAB)))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None,'CRC failure'
        names=z.namelist();assert len(names)==len(set(names))
        assert len(names)==len(files)+1
        for rel,rec in records.items():
            assert z.getinfo('energy_method_lab/'+rel).file_size==rec['bytes']
    download_verification=OUT/'energy_methods_v9_verification.json'
    verified=json.loads(download_verification.read_text())
    verified['distribution_package']={
        'filename':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive),
        'zip_crc_checked':True,'archive_entries':len(files)+1,
        'project_files_in_archive':len(files),
        'note':'Download verification adds archive checks to the unchanged experiment verification inside the archive.'}
    verified['download_document_hashes']={p.name:sha(p) for p in [
        OUT/'energy_methods_v9_report_ko.md',OUT/'energy_methods_v9_primary_comparisons.csv']}
    download_verification.write_text(json.dumps(verified,ensure_ascii=False,indent=2)+'\n')
    artifacts=[]
    for p in sorted(OUT.iterdir()):
        if p.is_file():artifacts.append({'filename':p.name,'bytes':p.stat().st_size,'sha256':sha(p)})
    audit=WORKSPACE/'v9_package_audit.json'
    audit.write_text(json.dumps({'status':'passed','zip_crc_checked':True,
        'project_files_in_archive':len(files),'archive_entries':len(files)+1,
        'artifacts':artifacts},indent=2)+'\n')
    print(audit.read_text())


if __name__=='__main__':main()
