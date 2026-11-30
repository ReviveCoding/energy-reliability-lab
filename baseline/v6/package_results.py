"""Package all required sources and results; omit duplicate v6 replay directories."""
from __future__ import annotations
import argparse, gzip, hashlib, json, re, zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();dest=args.output.resolve()
    verification=json.loads((HERE/'VERIFICATION.json').read_text());export=json.loads((HERE/'RESULT_EXPORT.json').read_text())
    assert verification['status']=='passed'
    assert (HERE/'verification/INTEGRATED_REPORT_REVIEW.md').is_file(),'Final independent report review not present'
    for name in ['REPORT_KO.md','REVIEW_LOG.md','README.md']:
        body=(HERE/name).read_text()
        assert '—' not in body and not re.search(r'\*\*[^\n]+\*\*|^\s*\* ',body,re.M),name
        assert body.count('```')%2==0,name
    prefix='energy_method_lab'
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if any(x in ['__pycache__','.git'] for x in rel.parts) or p.suffix=='.pyc':continue
        if rel.parts[0]=='v6' and len(rel.parts)>2 and rel.parts[2] in ['reproduction','reproduced']:continue
        if rel.as_posix() in ['v6/MANIFEST.sha256','v6/DELIVERY_QA.json']:continue
        files.append(p)
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    parent=json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())['files']
    assert all(hashes.get(k)==v for k,v in parent.items()),'Parent preservation failed'
    manifest='\n'.join(f'{value}  {key}' for key,value in hashes.items())+'\n'
    manifest+='\n# Excludes this manifest and the packaging QA receipt. All experiment sources and result files are included.\n'
    (HERE/'MANIFEST.sha256').write_text(manifest)
    archive=dest/'energy_methods_v6_code_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in files:z.write(p,str(Path(prefix)/p.relative_to(ROOT)))
        z.write(HERE/'MANIFEST.sha256',f'{prefix}/v6/MANIFEST.sha256')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        names=z.namelist();assert len(names)==len(set(names))
        assert all(not n.startswith('/') and '..' not in Path(n).parts for n in names)
        assert all(f'{prefix}/{p}' in names for p in parent)
    compressed=dest/'energy_methods_v6_results.csv.gz'
    h=hashlib.sha256()
    with gzip.open(compressed,'rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    assert h.hexdigest()==export['output_sha256']
    qa=dict(status='passed',parent_files_unchanged=len(parent),invariant_tests=verification['invariant_tests'],
            reproduced_csvs=verification['independent_process_csvs'],raw_method_records=export['primary_rows'],
            exported_scalar_metric_rows=export['metric_rows'],missing_inapplicable_cells=export['missing_metric_cells'],
            nonfinite_exported_values=export['positive_infinite_cells']+export['negative_infinite_cells'],
            final_csv_sha256=export['output_sha256'],gzip_roundtrip_sha256=h.hexdigest(),
            package_body_files=len(files),package_files_with_manifest_and_qa=len(files)+2,
            package_body_crc='passed',package_paths='relative, unique and without parent traversal',
            parent_snapshot_files_present_in_archive=True,preview_or_render_performed=False,
            initial_market_report_included=True,
            manifest_exclusions=['v6/MANIFEST.sha256','v6/DELIVERY_QA.json'],
            replay_copy_exclusion='Only v6/<suite>/reproduction and reproduced directories omitted; stored receipts retained; all v1-v5 snapshot files included.')
    (HERE/'DELIVERY_QA.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(archive,'a',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        z.write(HERE/'DELIVERY_QA.json',f'{prefix}/v6/DELIVERY_QA.json')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))==len(files)+2
    products=[dest/n for n in ['energy_methods_v6_report_ko.md','energy_methods_v6_code_results.zip',
        'energy_methods_v6_results.csv.gz','energy_methods_v6_review_log_ko.md','energy_methods_v6_market_signal_initial_ko.md']]
    receipt=dict(status='passed',final_zip_crc='passed',files=[dict(filename=p.name,bytes=p.stat().st_size,sha256=digest(p)) for p in products])
    (dest/'energy_methods_v6_delivery_manifest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
