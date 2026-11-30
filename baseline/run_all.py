"""Reproduce the locked experiments and compare numerical results to the snapshot.

No browser, preview, accelerator or external service is started by this script.
The original results directories remain untouched. See README.md for scope.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'reproduced')
    ap.add_argument('--tests-only', action='store_true')
    ap.add_argument('--skip-tests', action='store_true')
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logs = out/'logs'
    logs.mkdir(exist_ok=True)
    env = dict(os.environ)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    records = []

    def execute(name, command, cwd=ROOT):
        start = time.perf_counter()
        result = subprocess.run(command, cwd=cwd, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (logs/f'{name}.txt').write_text(result.stdout)
        record = dict(stage=name, returncode=result.returncode,
                      elapsed_seconds=time.perf_counter()-start,
                      command=command, cwd=str(cwd))
        records.append(record)
        print(f'{name}: {"passed" if result.returncode == 0 else "FAILED"}', flush=True)
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect {logs/name}.txt')

    if not args.skip_tests:
        execute('test_provenance', [sys.executable, '-m', 'unittest',
                                    'common.test_provenance', '-v'])
        for name in ('market_signal','physical_twin','deviceguard'):
            execute(f'test_{name}', [sys.executable, '-m', 'unittest', 'discover', '-v'], ROOT/name)
        execute('independent_privacy_audit', [sys.executable, '-m', 'common.audit_privacy',
                                             '--output', str(out/'privacy_audit.json')])
    comparisons = []
    if not args.tests_only:
        execute('verify_data', [sys.executable, str(ROOT/'data/fetch_data.py')])
        execute('market_signal', [sys.executable, str(ROOT/'market_signal/run.py'),
                                  '--data', str(ROOT/'data/appliances_energy.csv'),
                                  '--output', str(out/'market_signal')])
        execute('physical_twin', [sys.executable, str(ROOT/'physical_twin/run.py'),
                                  '--uci-data', str(ROOT/'data/appliances_energy.csv'),
                                  '--output', str(out/'physical_twin')])
        execute('deviceguard', [sys.executable, str(ROOT/'deviceguard/run.py'),
                                '--output', str(out/'deviceguard')])
        import pandas as pd
        for group, filename in (
            ('market_signal','market_rows.csv'), ('market_signal','signal_rows.csv'),
            ('physical_twin','physical_per_seed.csv'), ('physical_twin','twin_per_seed.csv'),
            ('deviceguard','all_runs.csv')):
            original = ROOT/group/'results'/filename
            repeated = out/group/filename
            a, b = pd.read_csv(original), pd.read_csv(repeated)
            pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-12)
            comparisons.append(dict(project_group=group, file=filename, rows=len(a),
                                    numerical_match=True, rtol=1e-10, atol=1e-12,
                                    snapshot_sha256=hashlib.sha256(original.read_bytes()).hexdigest()))
        print('All five per-seed result tables reproduced.', flush=True)
    report = {'status':'passed','stages':records,'numerical_comparisons':comparisons,
              'tests_only':args.tests_only,'original_results_overwritten':False}
    (out/'verification.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
