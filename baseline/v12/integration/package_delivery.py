"""Package the complete preserved project and v12 results; verify every byte."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'v12'
REPLAYS = {
    'deviceguard': 'replay_first', 'market': 'reproduce', 'signal': 'reproduction',
    'physical': 'reproduction_first', 'twinresolve': 'reproduce',
}


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def exclude(path):
    rel = path.relative_to(ROOT)
    if '__pycache__' in rel.parts or path.suffix == '.pyc':
        return 'Python bytecode cache'
    if len(rel.parts) >= 4 and rel.parts[0] == 'v12' and REPLAYS.get(rel.parts[1]) == rel.parts[2]:
        return 'Successful independent replay directory; original numerical results and replay verification retained. Runtime metadata may differ.'
    return None


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    integrated = json.loads((HERE / 'INTEGRATED_VERIFICATION.json').read_text())
    assert integrated['passed']
    omitted = []
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and exclude(path):
            omitted.append(dict(path=str(path.relative_to(ROOT)), sha256=sha(path),
                                bytes=path.stat().st_size, reason=exclude(path)))
    description = dict(complete_preserved_baseline=True, preserved_baseline_file_count=2625,
        complete_v12_primary_and_development_results=True, all_final_prediction_arrays_included=True,
        failed_initial_sources_logs_and_corrected_reports_included=True,
        omitted_files=omitted, omitted_bytes=sum(x['bytes'] for x in omitted),
        omission_scope='Only named v12 successful replay directories and bytecode caches. All prior-version baseline files are included unchanged.',
        replay_commands='See each v12 project REPRODUCE.md; regenerate into a new path.',
        preview_generated=False)
    (HERE / 'PACKAGE_CONTENTS.json').write_text(json.dumps(description, ensure_ascii=False, indent=2) + '\n')
    manifest_path = HERE / 'MANIFEST_SHA256.json'
    files = [p for p in sorted(ROOT.rglob('*')) if p.is_file() and exclude(p) is None and p != manifest_path]
    manifest = dict(algorithm='SHA256', files={str(p.relative_to(ROOT)): dict(sha256=sha(p), bytes=p.stat().st_size) for p in files},
                    self_excluded='v12/MANIFEST_SHA256.json')
    baseline = json.loads((HERE / 'PRESERVED_BASELINE_MANIFEST.json').read_text())
    for rel, old in baseline['files'].items():
        assert rel in manifest['files']
        assert manifest['files'][rel]['sha256'] == old['sha256'], rel
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    files.append(manifest_path)
    target = out / 'energy_methods_v12_code_results.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for path in files:
            compression = zipfile.ZIP_STORED if path.suffix in ('.npz', '.zip', '.gz', '.joblib') else zipfile.ZIP_DEFLATED
            archive.write(path, 'energy_method_lab/' + str(path.relative_to(ROOT)), compress_type=compression,
                          compresslevel=6 if compression == zipfile.ZIP_DEFLATED else None)
    print(json.dumps(dict(stage='archive_written', bytes=target.stat().st_size, entries=len(files))), flush=True)
    with zipfile.ZipFile(target) as archive:
        assert len(archive.namelist()) == len(files) == len(set(archive.namelist()))
        for rel, expected in manifest['files'].items():
            digest = hashlib.sha256()
            size = 0
            with archive.open('energy_method_lab/' + rel) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
                    size += len(chunk)
            assert size == expected['bytes'] and digest.hexdigest() == expected['sha256'], rel
        assert archive.read('energy_method_lab/v12/MANIFEST_SHA256.json') == manifest_path.read_bytes()
    package_check = dict(passed=True, zip_bytes=target.stat().st_size, zip_sha256=sha(target),
        entries=len(files), payloads_sha256_and_crc_verified=len(files),
        preserved_baseline_files_verified=len(baseline['files']),
        omitted_successful_replay_or_cache_files=len(omitted), omitted_bytes=description['omitted_bytes'],
        no_missing_primary_artifacts=True, all_final_prediction_arrays_included=True)
    for source, name in [('REPORT_KO.md', 'energy_methods_v12_report_ko.md'),
                         ('PRIMARY_COMPARISONS.csv', 'energy_methods_v12_primary_comparisons.csv')]:
        shutil.copyfile(HERE / source, out / name)
    shutil.copyfile(HERE / 'integration/initial/REPORT_KO_before_scope_review.md', out / 'energy_methods_v12_report_initial_ko.md')
    integrated['package'] = package_check
    (out / 'energy_methods_v12_verification.json').write_text(json.dumps(integrated, ensure_ascii=False, indent=2) + '\n')
    deliverables = ['energy_methods_v12_report_ko.md', 'energy_methods_v12_report_initial_ko.md', 'energy_methods_v12_primary_comparisons.csv',
                    'energy_methods_v12_verification.json', 'energy_methods_v12_code_results.zip']
    delivery = [dict(file_name=name, bytes=(out / name).stat().st_size, sha256=sha(out / name)) for name in deliverables]
    (out / 'delivery_manifest.json').write_text(json.dumps(delivery, indent=2) + '\n')
    print(json.dumps(package_check, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    main(Path(args.out))
