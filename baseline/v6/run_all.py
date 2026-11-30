"""Run the locked v6 pilots in separate Python processes without altering v1-v5."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
SUITES = {
    'deviceguard': 'test_methods',
    'market_signal': 'test_methods',
    'physical': 'test_invariants',
    'twinresolve': 'test_methods',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='New directory for this execution; existing directories are refused.')
    parser.add_argument('--projects', nargs='+', choices=list(SUITES), default=list(SUITES))
    parser.add_argument('--tests-only', action='store_true')
    parser.add_argument('--debug', action='store_true', help='Use excluded development seeds.')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    receipt = dict(started_utc=datetime.now(timezone.utc).isoformat(), python=sys.version,
                   tests_only=args.tests_only, debug=args.debug, projects=[])
    for name in args.projects:
        project = HERE/name
        print(f'Checking {name}', flush=True)
        command = [sys.executable, '-B', '-m', 'unittest', SUITES[name], '-v']
        with (out/f'{name}_tests.txt').open('w') as handle:
            test = subprocess.run(command, cwd=project, env=env, stdout=handle, stderr=subprocess.STDOUT)
        item = dict(project=name, test_exit_code=test.returncode)
        receipt['projects'].append(item)
        (out/'RUN_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
        if test.returncode:
            raise SystemExit(f'{name}: invariant tests failed; inspect {out/name}_tests.txt')
        if not args.tests_only:
            print(f'Running {name}', flush=True)
            command = [sys.executable, '-B', str(project/'run.py'), '--output', str(out/name)]
            if args.debug:
                command.append('--debug')
            with (out/f'{name}_run.txt').open('w') as handle:
                run = subprocess.run(command, cwd=project, env=env, stdout=handle, stderr=subprocess.STDOUT)
            item['run_exit_code'] = run.returncode
            (out/'RUN_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
            if run.returncode:
                raise SystemExit(f'{name}: run failed; inspect {out/name}_run.txt')
    receipt['completed_utc'] = datetime.now(timezone.utc).isoformat()
    receipt['status'] = 'passed'
    (out/'RUN_RECEIPT.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
