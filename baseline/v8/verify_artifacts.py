"""Verify preserved parents, frozen experiment inputs, and actual reproduction bytes."""
from pathlib import Path
import argparse, hashlib, json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITES = ['deviceguard', 'market_signal', 'physical', 'twinresolve']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_files(suite):
    d = HERE/suite
    if suite == 'deviceguard':
        x = json.loads((d/'PROTOCOL_LOCK.json').read_text())
        return [(ROOT/p, h) for p, h in x['source_sha256'].items()]+[(d/'protocol.json', x['protocol_sha256'])]
    x = json.loads((d/'protocol_lock.json').read_text())
    if suite == 'market_signal': return [(ROOT/p, h) for p, h in x['sha256'].items()]
    return [(d/p, h) for p, h in x['files'].items()]+[(ROOT/p, h) for p, h in x.get('dependencies', {}).items()]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reproduction-root', type=Path)
    args = p.parse_args()
    snapshot = json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())['files']
    missing, changed = [], []
    for item in snapshot:
        path = ROOT/item['path']
        if not path.exists(): missing.append(item['path'])
        elif sha(path) != item['sha256']: changed.append(item['path'])
    assert not missing and not changed, dict(missing=missing, changed=changed)
    inv = json.loads((HERE/'verification/invariant_suite/VERIFICATION.json').read_text())
    assert inv['status'] == 'passed'
    records = []; count = 0
    for suite in SUITES:
        frozen = locked_files(suite)
        for path, expected in frozen: assert sha(path) == expected, f'Frozen source changed: {path}'
        actual = HERE/suite/'results'
        if args.reproduction_root:
            replay = args.reproduction_root.resolve()/suite
        else:
            candidates = [HERE/suite/name for name in ['reproduction','reproduced'] if (HERE/suite/name).is_dir()]
            assert len(candidates) == 1, f'Need one actual reproduction directory: {suite}'
            replay = candidates[0]
        a = sorted(x.name for x in actual.glob('*.csv')); b = sorted(x.name for x in replay.glob('*.csv'))
        assert a and a == b, f'Reproduction CSV file set differs: {suite}'
        comparisons = []
        for name in a:
            h1, h2 = sha(actual/name), sha(replay/name)
            assert h1 == h2, f'Actual distinct-process CSV bytes differ: {suite}/{name}'
            comparisons.append(dict(file=name, sha256=h1, byte_identical=True))
        extras = []
        if suite == 'physical':
            assert sha(actual/'models.json') == sha(replay/'models.json')
            extras.append(dict(file='models.json', byte_identical=True, sha256=sha(actual/'models.json')))
        if suite == 'twinresolve':
            for directory in (actual, replay):
                cfg = json.loads((directory/'protocol.json').read_text())
                for seed in cfg['seeds']:
                    checkpoint = directory/'checkpoints'/str(seed)
                    manifest = json.loads((checkpoint/'COMPLETE.json').read_text())
                    assert manifest['seed'] == seed
                    for name, h in manifest['hashes'].items(): assert sha(checkpoint/name) == h
        count += len(a)
        records.append(dict(project=suite, source_and_protocol_hashes=len(frozen),
            reproduction_directory=str(replay.relative_to(ROOT)), csvs=comparisons, extras=extras))
    result = dict(status='passed', parent_files_unchanged=len(snapshot), invariant_tests=inv['invariant_tests'],
        independent_process_csvs=count, project_checks=records,
        same_seed_reproduction_is_not_new_evidence=True, all_parent_hashes_checked=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'project_checks'}))


if __name__ == '__main__': main()
