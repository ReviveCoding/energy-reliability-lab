"""Reproduce v3 in isolated Python processes without modifying prior versions."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
JOBS = {
    'market_signal': ('market_signal/run.py', 'market_signal', 'market_signal/results'),
    'physical': ('physical/run.py', 'physical', 'physical/results'),
    'twinresolve': ('twinresolve/run.py', 'twinresolve', 'twinresolve/results'),
    'deviceguard': ('deviceguard/run.py', 'deviceguard', 'deviceguard/results'),
    'deviceguard_age_holdout': ('deviceguard/run_age_holdout.py', None, 'deviceguard/age_holdout_results'),
    'market_residual_aux': ('market_signal/run_addendum.py', None, 'market_signal/addendum_results'),
}


def original_integrity():
    files = json.loads((HERE/'original_snapshot.json').read_text())['files']
    failed = [item['path'] for item in files if not (ROOT/item['path']).is_file()
              or hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest() != item['sha256']]
    if failed:
        raise AssertionError(f'Original files changed or missing: {failed}')
    return {'checked_files': len(files), 'changed_files': failed}


def compare(reference, output):
    results = []
    for candidate in sorted(output.glob('*.csv')):
        base = reference/candidate.name
        if not base.exists():
            continue
        identical = base.read_bytes() == candidate.read_bytes()
        item = {'file': candidate.name, 'byte_identical': identical}
        if not identical:
            a, b = pd.read_csv(base), pd.read_csv(candidate)
            assert list(a.columns) == list(b.columns) and a.shape == b.shape, candidate.name
            max_error = 0.0
            for col in a:
                if pd.api.types.is_numeric_dtype(a[col]) and pd.api.types.is_numeric_dtype(b[col]):
                    assert np.allclose(a[col], b[col], rtol=1e-10, atol=1e-12, equal_nan=True), (candidate.name,col)
                    delta = np.abs(a[col].to_numpy(float)-b[col].to_numpy(float))
                    if np.isfinite(delta).any():
                        max_error = max(max_error, float(np.nanmax(delta)))
                else:
                    assert a[col].fillna('').equals(b[col].fillna('')), (candidate.name,col)
            item['max_numeric_error'] = max_error
        item['sha256'] = hashlib.sha256(candidate.read_bytes()).hexdigest()
        results.append(item)
    if not results:
        raise AssertionError(f'No result tables compared: {reference}')
    return results


def run_job(name, spec, out, tests_only):
    runner, test_dir, reference_dir = spec
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    result = {'project': name}
    if test_dir:
        command = [sys.executable, '-B', '-m', 'unittest', 'discover', '-s', str(HERE/test_dir), '-p', 'test_*.py', '-v']
        proc = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
        (out/f'{name}_tests.log').write_text(proc.stdout+proc.stderr)
        result['tests_exit_code'] = proc.returncode
        if proc.returncode:
            raise RuntimeError(f'{name} tests failed; see {out/name}_tests.log')
    if tests_only:
        return result
    started = time.perf_counter()
    command = [sys.executable, '-B', str(HERE/runner), '--output', str(out/name)]
    proc = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    (out/f'{name}_run.log').write_text(proc.stdout+proc.stderr)
    result['run_exit_code'] = proc.returncode
    result['runtime_seconds'] = time.perf_counter()-started
    if proc.returncode:
        raise RuntimeError(f'{name} run failed; see {out/name}_run.log')
    result['compared_tables'] = compare(HERE/reference_dir, out/name)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--only', choices=list(JOBS))
    parser.add_argument('--tests-only', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a fresh output directory')
    out.mkdir(parents=True, exist_ok=True)
    integrity = original_integrity()
    chosen = {args.only:JOBS[args.only]} if args.only else JOBS
    if args.tests_only:
        chosen = {k:v for k,v in chosen.items() if v[1]}
    completed, failed = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_job, k, v, out, args.tests_only):k for k,v in chosen.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                completed.append(future.result())
                print(f'{name}: verified', flush=True)
            except Exception as error:
                failed.append({'project':name,'error':repr(error)})
                print(f'{name}: failed; inspect logs', flush=True)
    verification = {'original_before': integrity, 'original_after': original_integrity(),
                    'completed': completed, 'failed': failed, 'tests_only':args.tests_only}
    (out/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
