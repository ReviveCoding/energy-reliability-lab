"""Verify parent preservation, frozen source and actual reproduction CSV bytes."""
from pathlib import Path
import argparse, hashlib, json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITES = ['deviceguard', 'market_signal', 'physical', 'twinresolve']


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_files(suite):
    d = HERE/suite
    if suite == 'deviceguard':
        x = json.loads((d/'PROTOCOL_LOCK.json').read_text())
        return [(ROOT/p, h) for p, h in x['source_sha256'].items()]+[(d/'protocol.json', x['protocol_sha256'])]
    x = json.loads((d/'protocol_lock.json').read_text())
    if suite == 'market_signal': return [(ROOT/p, h) for p, h in x['sha256'].items()]
    records = [(d/p, h) for p, h in x['files'].items()]
    records += [(ROOT/p, h) for p, h in x.get('dependencies', {}).items()]
    return records


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reproduction-root', type=Path)
    args = p.parse_args()
    snapshot = json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())['records']
    missing, changed = [], []
    for record in snapshot:
        path = ROOT/record['path']
        if not path.exists(): missing.append(record['path'])
        elif sha(path) != record['sha256']: changed.append(record['path'])
    if missing or changed: raise AssertionError(dict(missing=missing, changed=changed))
    invariant = json.loads((HERE/'verification/invariant_suite/VERIFICATION.json').read_text())
    assert invariant['status'] == 'passed'
    suites = []; total = 0
    for suite in SUITES:
        locked = locked_files(suite)
        for path, expected in locked:
            if sha(path) != expected: raise AssertionError(f'Frozen source changed: {path}')
        actual = HERE/suite/'results'
        if args.reproduction_root:
            replay = args.reproduction_root.resolve()/suite
        else:
            found = [HERE/suite/x for x in ['reproduction', 'reproduced'] if (HERE/suite/x).is_dir()]
            if len(found) != 1: raise AssertionError(f'Need one actual reproduction directory for {suite}')
            replay = found[0]
        files = sorted(p.name for p in actual.glob('*.csv'))
        if not files or files != sorted(p.name for p in replay.glob('*.csv')):
            raise AssertionError(f'Reproduction file set differs: {suite}')
        records = []
        for name in files:
            a, b = sha(actual/name), sha(replay/name)
            if a != b: raise AssertionError(f'Reproduction bytes differ: {suite}/{name}')
            records.append(dict(file=name, sha256=a, byte_identical=True))
        total += len(records)
        suites.append(dict(project=suite, source_and_protocol_hashes=len(locked),
            reproduction_directory=str(replay.relative_to(ROOT)) if ROOT in replay.parents else str(replay),
            reproduction_comparison='actual distinct-process output bytes', csvs=records))
    result = dict(status='passed', parent_files_unchanged=len(snapshot),
        invariant_tests=invariant['invariant_tests'], independent_process_csvs=total,
        project_checks=suites, same_seed_reproduction_is_not_new_evidence=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'project_checks'}))


if __name__ == '__main__': main()
