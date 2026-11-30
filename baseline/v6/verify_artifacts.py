"""Verify frozen source files, untouched parents and independent-process CSV replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def check_map(base, mapping):
    failures = []
    for relative, expected in mapping.items():
        path = base/relative
        actual = sha(path) if path.is_file() else None
        if actual != expected:
            failures.append(dict(path=str(path), expected=expected, actual=actual))
    if failures:
        raise AssertionError(json.dumps(failures, indent=2))
    return len(mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--twin-reproduction', type=Path,
                        help='Optional actual independent-process Twin result directory.')
    parser.add_argument('--reproduction-root', type=Path,
                        help='Optional new run_all output containing every project directory.')
    parser.add_argument('--output', type=Path, default=HERE/'VERIFICATION.json')
    args = parser.parse_args()
    parent = json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())
    n_parent = check_map(ROOT, parent['files'])
    d = HERE/'deviceguard'
    lock = json.loads((d/'PROTOCOL_LOCK.json').read_text())
    counts = {'deviceguard': check_map(ROOT, lock['source_sha256']) +
              check_map(d, {'protocol.json': lock['protocol_sha256']})}
    lock = json.loads((HERE/'market_signal/protocol_lock.json').read_text())
    counts['market_signal'] = check_map(ROOT, lock['sha256'])
    lock = json.loads((HERE/'physical/protocol_lock.json').read_text())
    counts['physical'] = check_map(HERE/'physical', lock['files'])
    lock = json.loads((HERE/'twinresolve/protocol_lock.json').read_text())
    counts['twinresolve'] = (check_map(HERE/'twinresolve', lock['files']) +
                              check_map(ROOT, lock['dependencies']))
    layouts = {
        'deviceguard': ('reproduction', 'REPRODUCTION.json', 'TEST_RESULTS.txt'),
        'market_signal': ('reproduced', 'reproduction.json', 'invariant_tests_initial.txt'),
        'physical': ('reproduced', 'reproduction.json', 'results/invariant_tests.txt'),
        'twinresolve': (str(args.twin_reproduction) if args.twin_reproduction else None,
                        'REPRODUCTION.json', 'INITIAL_TESTS.txt'),
    }
    checks = []
    total_tests = total_csvs = 0
    for name, (reproduced, receipt_name, test_file) in layouts.items():
        project = HERE/name
        text = (project/test_file).read_text()
        matched = re.findall(r'Ran (\d+) tests?', text)
        assert matched and re.search(r'\bOK\b', text) and not re.search(r'FAILED\s*\(', text), name
        tests = int(matched[-1])
        total_tests += tests
        original = project/'results'
        assert (original/'summary.json').is_file(), f'{name}: missing completed summary'
        summary = json.loads((original/'summary.json').read_text())
        assert (summary.get('status') in ['passed', 'complete', 'completed'] or
                summary.get('completed') is True), (name, summary.get('status'))
        files = []
        replay = None
        if args.reproduction_root:
            replay = args.reproduction_root/name
            assert replay.is_dir(), replay
        elif reproduced:
            replay = Path(reproduced)
            if not replay.is_absolute():
                replay = project/replay
            if not replay.is_dir():
                assert not (name == 'twinresolve' and args.twin_reproduction), replay
                replay = None
        if replay is not None:
            assert {p.name for p in original.glob('*.csv')} == {p.name for p in replay.glob('*.csv')}, name
            for file in sorted(original.glob('*.csv')):
                actual, expected = sha(file), sha(replay/file.name)
                assert actual == expected, f'{name}/{file.name}: independent-process replay differs'
                files.append(dict(file=file.name, sha256=actual, byte_identical=True))
        else:
            # Portable verification of stored receipts does not itself rerun experiments.
            receipt = json.loads((project/receipt_name).read_text())
            assert receipt.get('status') == 'passed' or receipt.get('passed') is True, name
            for file in sorted(original.glob('*.csv')):
                actual = sha(file)
                assert actual in json.dumps(receipt), f'{name}/{file.name}: receipt missing hash'
                files.append(dict(file=file.name, sha256=actual, verified_against_stored_receipt=True))
        total_csvs += len(files)
        checks.append(dict(project=name, invariant_tests=tests, source_and_protocol_hashes=counts[name],
                           reproduction_comparison='actual separate-process files' if replay is not None else 'stored receipt',
                           csvs=files))
    answer = dict(status='passed', parent_files_unchanged=n_parent, invariant_tests=total_tests,
                   independent_process_csvs=total_csvs, project_checks=checks,
                   same_seed_reproduction_is_not_new_evidence=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(answer, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in answer.items() if k != 'project_checks'}))


if __name__ == '__main__':
    main()
