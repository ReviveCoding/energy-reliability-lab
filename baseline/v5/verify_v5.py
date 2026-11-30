"""Verify preservation, locked sources, CSV provenance, grains and saved tests."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import pandas as pd
from result_tables import TABLES

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_locked():
    paths = []
    d = json.loads((HERE/'deviceguard/PROTOCOL_LOCK.json').read_text())
    paths += [(ROOT/f, h) for f, h in d['source_sha256'].items()]
    paths.append((HERE/'deviceguard/protocol.json', d['protocol_sha256']))
    d = json.loads((HERE/'market_signal/protocol_lock.json').read_text())
    paths += [(ROOT/f, h) for f, h in d['sha256'].items()]
    d = json.loads((HERE/'physical/protocol_lock.json').read_text())
    paths += [(HERE/'physical'/f, h) for f, h in d['files'].items()]
    d = json.loads((HERE/'twinresolve/protocol_lock.json').read_text())
    paths += [(HERE/'twinresolve'/f, h) for f, h in d['sha256'].items()]
    paths += [(ROOT/f, h) for f, h in d['dependency_sha256'].items()]
    for path, expected in paths:
        assert path.is_file() and sha(path) == expected, f'locked source differs: {path}'
    return len({str(p.resolve()) for p, _ in paths})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--reproduction-root', type=Path)
    parser.add_argument('--output', type=Path, default=HERE/'VERIFICATION.json')
    args = parser.parse_args()
    parent = json.loads((HERE/'PARENT_SNAPSHOT.json').read_text())['files']
    for name, expected in parent.items():
        path = ROOT/name
        assert path.is_file() and sha(path) == expected, f'pre-v5 file changed: {name}'
    count_locked = check_locked()
    reproduction = []
    for project in ['deviceguard', 'market_signal', 'physical', 'twinresolve']:
        saved = json.loads((HERE/'verification'/f'{project}_reproduction.json').read_text())
        assert saved['status'] == 'passed'
        comparisons = []
        expected_files = {x['file'] for x in saved['comparisons']}
        actual_files = {p.name for p in (HERE/project/'results').glob('*.csv')}
        assert expected_files == actual_files, (project, expected_files ^ actual_files)
        if args.reproduction_root:
            fresh_files = {p.name for p in (args.reproduction_root/project).glob('*.csv')}
            assert fresh_files == expected_files, (project, fresh_files ^ expected_files)
        for entry in saved['comparisons']:
            origin = HERE/project/'results'/entry['file']
            original_hash = sha(origin)
            assert original_hash == entry['original_sha256']
            assert entry['byte_identical'] and entry['original_sha256'] == entry['reproduction_sha256']
            if args.reproduction_root:
                assert sha(args.reproduction_root/project/entry['file']) == original_hash
            comparisons.append(dict(file=entry['file'], sha256=original_hash))
        reproduction.append(dict(project=project, csv_count=len(comparisons), files=comparisons))
    rows = []
    for spec in TABLES:
        frame = pd.read_csv(HERE/spec['path'], keep_default_na=False)
        keys = ['seed', spec['method']]+spec['keys']
        assert not frame.duplicated(keys).any(), f'duplicate primary grain: {spec["path"]}'
        assert frame.seed.nunique() == 8, spec['path']
        assert set(spec['metrics']).issubset(frame.columns), spec['path']
        rows.append(dict(project=spec['project'], experiment=spec['experiment'],
                         source_file=spec['path'], rows=len(frame), seed_count=8))
    signal = pd.read_csv(HERE/'market_signal/results/offline_rows.csv', keep_default_na=False)
    null_rows = int((signal.dgp == 'null').sum())
    assert null_rows > 0, 'literal null DGP was incorrectly treated as missing'
    test_counts = {}
    for project in ['deviceguard', 'market_signal', 'physical', 'twinresolve']:
        log = (HERE/'verification/integration_tests'/f'{project}_tests.txt').read_text()
        match = re.search(r'Ran (\d+) tests?', log)
        assert match and log.rstrip().endswith('OK'), f'test gate failed: {project}'
        test_counts[project] = int(match.group(1))
    inventory = [dict(path=str(p.relative_to(HERE)), sha256=sha(p), bytes=p.stat().st_size)
                 for project in ['deviceguard', 'market_signal', 'physical', 'twinresolve']
                 for p in sorted((HERE/project/'results').glob('*.csv'))]
    (HERE/'CSV_INVENTORY.json').write_text(json.dumps(inventory, indent=2)+'\n')
    verification = dict(status='passed', preserved_parent_files=len(parent), distinct_locked_files=count_locked,
                        invariant_tests=test_counts, total_invariant_tests=sum(test_counts.values()),
                        csv_reproduction_count=sum(x['csv_count'] for x in reproduction),
                        reproduction_validation='fresh bytes' if args.reproduction_root else 'saved comparisons and current originals',
                        primary_table_rows=rows, total_primary_rows=sum(x['rows'] for x in rows),
                        literal_null_dgp_rows=null_rows,
                        notes=['Same-seed reproduction is not independent statistical evidence.',
                               'Eight seeds are the paired unit; methods/conditions/metrics are dependent.',
                               'Documentation and post-hoc diagnostics are separate from locked experiments.'])
    args.output.resolve().write_text(json.dumps(verification, indent=2)+'\n')
    print(json.dumps(verification), flush=True)


if __name__ == '__main__':
    main()
