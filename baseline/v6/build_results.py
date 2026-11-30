"""Lossless long-form v6 measurement export with source-row and unit provenance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECTS = ['deviceguard', 'market_signal', 'physical', 'twinresolve']
FIELDS = ['project', 'experiment', 'dataset', 'scenario', 'seed', 'method',
          'metric', 'value', 'value_status', 'unit', 'condition_json', 'source_file', 'source_row']


def choose(row, explicit, candidates, fallback=''):
    if explicit:
        return row[explicit]
    for key in candidates:
        if key in row:
            return row[key]
    return fallback


def actual_unit(unit, row):
    if unit == 'twin_energy':
        return 'Wh' if row.get('track', '').startswith('uci_') else 'normalized_energy'
    if unit in ['market_primary', 'standardized MSE for mse; Wh for Wh_mae']:
        return 'Wh' if row.get('objective') == 'Wh_mae' else 'model_target_squared'
    return unit


def export(output):
    inventories = []
    totals = dict(primary_rows=0, metric_rows=0, missing_metric_cells=0,
                  positive_infinite_cells=0, negative_infinite_cells=0, tables=[])
    with output.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for folder in PROJECTS:
            inv = json.loads((HERE/folder/'result_inventory.json').read_text())
            specs = inv.get('primary_tables')
            if specs is None:
                specs = []
                for original in inv['tables']:
                    if original.get('include_in_combined_metrics'):
                        prefix = f'v6/{folder}/'
                        spec = dict(original)
                        spec['path'] = spec['path'].removeprefix(prefix)
                        spec['grain'] = spec.get('grain', spec.get('grain_columns'))
                        specs.append(spec)
            for spec in specs:
                path = HERE/folder/spec['path']
                metrics = spec['metrics']
                seen, seeds = set(), set()
                count = metric_count = missing = 0
                with path.open(newline='', encoding='utf-8') as source:
                    reader = csv.DictReader(source)
                    assert set(spec['grain']).issubset(reader.fieldnames), path
                    assert set(metrics).issubset(reader.fieldnames), path
                    for row_number, row in enumerate(reader, 1):
                        key = tuple(row[k] for k in spec['grain'])
                        if key in seen:
                            raise ValueError(f'Duplicate primary grain: {path}:{row_number}:{key}')
                        seen.add(key)
                        if row.get('seed'):
                            seeds.add(int(row['seed']))
                        count += 1
                        # Preserve literal category names such as "null" as strings.
                        conditions = {k: row[k] for k in spec['grain']}
                        name = spec.get('project', inv.get('project', folder))
                        if folder == 'market_signal':
                            name = 'MarketForge-QTR' if 'market' in path.name else 'SignalForge-QX'
                        else:
                            name = {'deviceguard': 'DeviceGuard', 'physical': 'Physical',
                                    'twinresolve': 'TwinResolve'}.get(folder, name)
                        dataset = choose(row, spec.get('dataset_column'), ['dataset', 'track'],
                                         spec.get('dataset', 'synthetic'))
                        scenario = choose(row, spec.get('scenario_column'),
                                          ['scenario', 'condition', 'mechanism', 'dgp'], 'not_applicable')
                        method = choose(row, spec.get('method_column'), ['method', 'policy', 'calibrator'])
                        if not method:
                            raise ValueError(f'Missing method identity: {path}')
                        for metric, unit in metrics.items():
                            raw = row[metric]
                            if raw == '' or raw.lower() == 'nan':
                                missing += 1
                                continue
                            if raw.lower() in ['true', 'false']:
                                raw = str(int(raw.lower() == 'true'))
                            value = float(raw)
                            if math.isnan(value):
                                raise ValueError(f'Unexpected NaN: {path}:{row_number}:{metric}')
                            status = 'finite'
                            if math.isinf(value):
                                status = 'positive_infinity' if value > 0 else 'negative_infinity'
                                totals['positive_infinite_cells' if value > 0 else 'negative_infinite_cells'] += 1
                            writer.writerow(dict(project=name, experiment=spec.get('experiment', path.stem),
                                dataset=dataset, scenario=scenario, seed=row.get('seed', ''), method=method,
                                metric=metric, value=repr(value), value_status=status, unit=actual_unit(unit, row),
                                condition_json=json.dumps(conditions, ensure_ascii=False, sort_keys=True),
                                source_file=f'v6/{folder}/{spec["path"]}', source_row=row_number))
                            metric_count += 1
                item = dict(project=name, source_file=f'v6/{folder}/{spec["path"]}',
                            primary_rows=count, metric_rows=metric_count, missing_metric_cells=missing,
                            seeds=sorted(seeds), grain=spec['grain'], role=spec.get('role', 'primary method measurements'),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                totals['tables'].append(item)
                totals['primary_rows'] += count
                totals['metric_rows'] += metric_count
                totals['missing_metric_cells'] += missing
    totals['output_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    totals['statistical_note'] = ('Rows and scalar metric cells are bookkeeping counts, not independent sample sizes. '
                                 'Paired seed is the replication unit. Reproduction runs are excluded.')
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = export(args.output)
    (HERE/'RESULT_EXPORT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'tables'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
