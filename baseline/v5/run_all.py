"""Reproduce the five v5 method pilots without opening generated files."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
JOBS = [('deviceguard', 'test_methods'), ('market_signal', 'test_methods'),
        ('physical', 'test_invariants'), ('twinresolve', 'test_methods')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', choices=[x[0] for x in JOBS])
    parser.add_argument('--tests-only', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'logs').mkdir()
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    records = []
    for name, tests in JOBS:
        if args.only and name != args.only:
            continue
        stages = [('tests', [sys.executable, '-B', '-m', 'unittest', tests, '-v'])]
        if not args.tests_only:
            stages.append(('run', [sys.executable, '-B', str(HERE/name/'run.py'), '--output', str(out/name)]))
            if name == 'twinresolve':
                stages.append(('notes', [sys.executable, '-B', str(HERE/name/'build_notes.py'),
                                        '--results', str(out/name), '--report', str(out/name/'METHODS_RESULTS.md')]))
        for stage, command in stages:
            print(f'Running {name}: {stage}', flush=True)
            started = time.perf_counter()
            with (out/'logs'/f'{name}_{stage}.txt').open('w') as log:
                process = subprocess.run(command, cwd=HERE/name, env=env, stdout=log, stderr=subprocess.STDOUT)
            records.append(dict(project=name, stage=stage, returncode=process.returncode,
                                elapsed_seconds=time.perf_counter()-started,
                                completed_utc=datetime.now(timezone.utc).isoformat()))
            (out/'RUN_STATUS.json').write_text(json.dumps(records, indent=2)+'\n')
            if process.returncode:
                raise RuntimeError(f'{name} {stage} failed; inspect saved log')
    print('All requested v5 runs completed. Generated files were not opened.', flush=True)


if __name__ == '__main__':
    main()
