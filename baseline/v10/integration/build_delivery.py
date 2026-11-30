"""Package completed v10 research outputs without changing experiment sources."""
from pathlib import Path
import argparse, hashlib, json, re, shutil, zipfile
from datetime import datetime, timezone
import pandas as pd

HERE = Path(__file__).resolve().parent
V10 = HERE.parent
LAB = V10.parent
PROJECTS = ['deviceguard', 'market', 'signal', 'physical', 'twinresolve']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def dump(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); out = args.output.resolve(); out.mkdir(exist_ok=True, parents=True)
    audit = json.loads((HERE/'ARITHMETIC_AUDIT.json').read_text())
    assert audit['passed'] and len(audit['projects']) == 5
    assert audit['parent_preservation']['unchanged'] and audit['parent_preservation']['checked'] == 4422
    overview = (HERE/'OVERVIEW_KO.md').read_text()
    assert '[[PENDING' not in overview and 'TODO' not in overview
    pieces = [overview, (HERE/'SOURCES_AND_SCOPE_KO.md').read_text()]
    verification = {}
    for index, name in enumerate(PROJECTS):
        root = V10/name
        report = (root/'METHODS_RESULTS.md').read_text()
        assert '**' not in report and '—' not in report, name
        report = re.sub(r'^(#{1,4}) ', r'##\1 ', report, flags=re.M)
        pieces += [f'## 부록 {chr(65+index)}. {name} 전체 방법과 결과\n', report]
        verification[name] = json.loads((root/'VERIFICATION.json').read_text())
        assert verification[name].get('passed') is not False
    text = '\n\n'.join(pieces).strip()+'\n'
    assert '**' not in text and '—' not in text
    report_path = out/'energy_methods_v10_report_ko.md'; report_path.write_text(text)
    (V10/'REPORT_KO.md').write_text(text)
    comparisons = pd.read_csv(HERE/'primary_comparisons_recomputed.csv', keep_default_na=False)
    assert len(comparisons) == 42 and comparisons.project.nunique() == 5
    columns = ['project','comparison_role','family','scope','condition','response_type','dataset',
        'budget_per_case','price','cap','delay','candidate','reference','metric','unit','lower_is_better',
        'n_pairs','candidate_mean','reference_mean','difference','relative_change_percent',
        'ci95_low','ci95_high','p_t','p_t_holm','p_sign','p_sign_holm','wins','ties','losses',
        'practical_margin','practical_mean_improvement','practical_fraction',
        'practical_contrast_mean','practical_simultaneous95_low','practical_simultaneous95_high',
        'practical_confirmed','independent_unit','inference_scope','source_file','arithmetic_recomputed']
    csv_path = out/'energy_methods_v10_primary_comparisons.csv'
    comparisons[[c for c in columns if c in comparisons]].to_csv(csv_path, index=False, float_format='%.17g')
    shutil.copyfile(csv_path, V10/'PRIMARY_COMPARISONS.csv')
    # Include every previous Python file because some source locks also hash
    # unused runners. Include small protocol files and the frozen transfer model.
    paths = {p for p in LAB.rglob('*.py') if not p.is_relative_to(V10) and '__pycache__' not in p.parts}
    for filename in ['protocol.json','config.json']:
        paths.update(p for p in LAB.rglob(filename) if not p.is_relative_to(V10))
    paths.add(LAB/'v9/signal/phase2_cost/training/policy_models.json')
    paths.add(LAB/'v9/external_data/tetouan_power_consumption.csv')
    for name in ['deviceguard','market']:
        deps = json.loads((V10/name/'DEPENDENCIES.json').read_text())
        for key in ['runtime_python_files','hash_checked_files','required_data_and_config']:
            paths.update(LAB/p for p in deps.get(key, []))
    signal = json.loads((V10/'signal/source_lock.json').read_text())
    paths.update(LAB/p for p in signal['sha256'])
    twin = json.loads((V10/'twinresolve/protocol_lock.json').read_text())
    paths.update(LAB/p for p in twin['dependencies'])
    excluded = []
    for p in V10.rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix == '.pyc': continue
        rel = p.relative_to(V10).as_posix()
        if rel.startswith('physical/reproduction/') or rel in ['integration/BUNDLE_MANIFEST.json',
                'integration/DELIVERY_RECORD.json']:
            excluded.append(rel); continue
        paths.add(p)
    assert all(p.is_file() for p in paths)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), root='energy_method_lab',
        entries={p.relative_to(LAB).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(paths)},
        full_previous_results_included=False, previous_sources_and_required_inputs_included=True,
        omitted_duplicate='physical/reproduction contains a second identical copy of11 final files; verification retains all hashes',
        manifest_self_hash_omitted=True)
    manifest_path = HERE/'BUNDLE_MANIFEST.json'; dump(manifest_path,manifest); paths.add(manifest_path)
    archive = out/'energy_methods_v10_code_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in sorted(paths):z.write(p,Path('energy_method_lab')/p.relative_to(LAB))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == len(paths)
        for name, item in manifest['entries'].items():
            h=hashlib.sha256()
            with z.open('energy_method_lab/'+name) as f:
                for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
            assert h.hexdigest() == item['sha256'], name
    decisions = json.loads((HERE/'PROJECT_DECISIONS.json').read_text())
    summary = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        implementation_and_declared_evaluation_completed=True,
        universal_performance_improvement_claimed=False, final_result_parameter_retuning=False,
        project_decisions=decisions, arithmetic_audit=audit, project_verification=verification,
        archive=dict(filename=archive.name,bytes=archive.stat().st_size,sha256=sha(archive),
                     crc_passed=True,entries=len(paths),all_entry_sha256_verified=True),
        report=dict(filename=report_path.name,sha256=sha(report_path)),
        primary_comparisons=dict(filename=csv_path.name,rows=len(comparisons),sha256=sha(csv_path)))
    verification_path = out/'energy_methods_v10_verification.json';dump(verification_path,summary)
    record = dict(files=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p))
        for p in [report_path,archive,csv_path,verification_path]],archive_entries=len(paths))
    dump(HERE/'DELIVERY_RECORD.json',record);print(json.dumps(record,ensure_ascii=False))


if __name__ == '__main__':main()
