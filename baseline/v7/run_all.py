"""Run the frozen v7 suites in isolated CPU subprocesses and new destinations."""
from pathlib import Path
import argparse, json, os, re, subprocess, sys

HERE = Path(__file__).resolve().parent
TESTS = {'deviceguard': 'test_methods.py', 'market_signal': 'test_methods.py',
         'physical': 'test_invariants.py', 'twinresolve': 'test_methods.py'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--projects', nargs='+', choices=list(TESTS), default=list(TESTS))
    p.add_argument('--tests-only', action='store_true'); p.add_argument('--debug', action='store_true')
    args = p.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE']:
        env[key] = '1'
    records = []
    for suite in args.projects:
        cwd = HERE/suite
        test = subprocess.run([sys.executable, '-B', TESTS[suite]], cwd=cwd, env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out/(suite+'_tests.log')).write_text(test.stdout)
        match = re.search(r'Ran (\d+) tests?', test.stdout)
        record = dict(project=suite, test_exit_code=test.returncode,
                      invariant_tests=int(match.group(1)) if match else None,
                      test_log=suite+'_tests.log')
        records.append(record)
        if test.returncode or match is None:
            (out/'VERIFICATION.json').write_text(json.dumps(dict(status='failed', projects=records), indent=2)+'\n')
            raise RuntimeError(f'{suite} invariant tests failed; see saved log')
        if not args.tests_only:
            cmd = [sys.executable, '-B', 'run.py', '--output', str(out/suite)]
            if args.debug: cmd.append('--debug')
            with (out/(suite+'_run.log')).open('w') as log:
                run = subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            record['run_exit_code'] = run.returncode
            if run.returncode:
                (out/'VERIFICATION.json').write_text(json.dumps(dict(status='failed', projects=records), indent=2)+'\n')
                raise RuntimeError(f'{suite} execution failed; see saved log')
        print(json.dumps(record), flush=True)
    result = dict(status='passed', tests_only=args.tests_only, debug=args.debug,
                  invariant_tests=sum(r['invariant_tests'] for r in records), projects=records)
    (out/'VERIFICATION.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__': main()
