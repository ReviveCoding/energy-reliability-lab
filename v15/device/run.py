"""Registered DeviceGuard-Sense development, selection, lock, and once-only final."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import pandas as pd
from methods import ROOT, HERE, study_seed

ARTIFACTS = ROOT/'artifacts/v15/device'


def dump(path, value, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment():
    return dict(python=platform.python_version(), packages={name:importlib.metadata.version(name)
                for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib', 'threadpoolctl')}, threads=1)


def sources():
    paths = list(HERE.glob('*.py')) + [ROOT/'plans/v15-device-stale-evidence.md', ROOT/'config/v15_seed_registry.json',
            ROOT/'config/frozen_files.json', ROOT/'docs/EXPERIMENT_CONTRACT.md']
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}


def registry():
    return json.loads((ROOT/'config/v15_seed_registry.json').read_text())['deviceguard_sense']


def choose_rate():
    rows = pd.read_csv(ARTIFACTS/'development/per_seed.csv', keep_default_na=False)
    candidate = rows[(rows.response_type == 'heterogeneous') & rows.policy.str.startswith('fresh_')]
    estimates = candidate.groupby('policy').total_objective_mse_plus_price.mean()
    stable = rows[(rows.response_type == 'heterogeneous') & rows.condition.isin(['ar1','seasonal'])].groupby(['condition','policy']).total_objective_mse_plus_price.mean().unstack('policy')
    harms = {name:max(float((stable[name]/stable[ref]-1).max()) for ref in ['anchor_monitor_horizon','sensitivity_optional']) for name in estimates.index}
    eligible = [name for name in estimates.index if harms[name] <= .01]
    selected = min(eligible, key=lambda name:(estimates[name],name)) if eligible else min(estimates.index,key=lambda name:(harms[name],estimates[name],name))
    result = dict(selected_process_rate=.01, primary_policy=selected, selected_policy=selected, stable_harm=harms, development_eligible=bool(eligible),
                  development_macro_J={str(k):float(v) for k,v in estimates.items()},
                  rule='minimum development macro J among stable-harm eligible candidates; otherwise minimum worst stable harm; ties alphabetical',
                  selected_utc=datetime.now(timezone.utc).isoformat(), development_seeds=registry()['development'],
                  final_seeds_evaluated=False)
    dump(ARTIFACTS/'selected_parameters.json', result, exclusive=True)
    return result


def lock():
    selected = json.loads((ARTIFACTS/'selected_parameters.json').read_text())
    for stage in ('development', 'selection'):
        completion = json.loads((ARTIFACTS/stage/'COMPLETION.json').read_text())
        assert completion['complete']
        assert completion['seeds'] == registry()[stage]
    tests = subprocess.run([sys.executable, '-B', str(HERE/'test_contracts.py')], cwd=ROOT,
                           capture_output=True, text=True)
    (ARTIFACTS/'prelock_tests.txt').write_text(tests.stdout+tests.stderr)
    if tests.returncode:
        raise RuntimeError('Contract tests failed before protocol lock')
    baseline = subprocess.run([sys.executable, '-B', str(ROOT/'start.py'), '--check'], cwd=ROOT,
                              capture_output=True, text=True, check=True)
    dump(ARTIFACTS/'protocol_lock.json', dict(
        locked_utc=datetime.now(timezone.utc).isoformat(), final_seeds_untouched=True,
        source_sha256=sources(), environment=environment(), selected_parameters=selected,
        selected_parameters_sha256=sha(ARTIFACTS/'selected_parameters.json'),
        seed_registry=registry(), baseline_check=baseline.stdout.strip(),
        baseline_protocol_sha256=sha(ROOT/'baseline/v12/deviceguard/protocol.json'),
        primary_family=['fresh_vs_anchor_monitor_horizon_macro','fresh_vs_sensitivity_optional_macro','fresh_vs_none_macro'],
        state_harm_family=['ar1_vs_v12','ar1_vs_sensitivity','seasonal_vs_v12','seasonal_vs_sensitivity',
                           'regime_vs_none','post_sentinel_vs_none','after_audit_vs_none'],
        mechanism_family=['fresh_vs_v14_safe','fresh_recent_vs_cumulative'],
        scope='synthetic registered primary budget/price; all three response types diagnostic',
        exact_v13_replay='PENDING_ORIGINAL_SOURCE', waiting_opportunity_cost_in_J=False,
        final_gate='root readiness review required before final command'), exclusive=True)
    print('Locked source, environment, seed registry, selection, and inference families.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['smoke', 'development', 'selection', 'lock', 'final'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--confirm-locked-final', action='store_true')
    args = parser.parse_args()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if args.phase == 'lock':
        lock()
        return
    c = json.loads((ROOT/'baseline/v12/deviceguard/protocol.json').read_text())
    phase = args.phase
    seeds = registry()['debug'][:1] if phase == 'smoke' else registry()[phase]
    rates = [.01]
    if phase in ('selection', 'final'):
        if not (ARTIFACTS/'selected_parameters.json').exists():
            choose_rate()
        rates = [json.loads((ARTIFACTS/'selected_parameters.json').read_text())['selected_process_rate']]
    if phase == 'final':
        if not args.confirm_locked_final:
            raise RuntimeError('Final is sealed. Explicit locked-final command required after readiness review.')
        locked = json.loads((ARTIFACTS/'protocol_lock.json').read_text())
        assert locked['source_sha256'] == sources(), 'Source/protocol changed after lock'
        assert locked['environment'] == environment(), 'Execution environment changed after lock'
        assert locked['selected_parameters_sha256'] == sha(ARTIFACTS/'selected_parameters.json')
    out = ARTIFACTS/phase
    current = dict(phase=phase, seeds=seeds, rates=rates, source_sha256=sources(),
                   environment=environment(), baseline_protocol_sha256=sha(ROOT/'baseline/v12/deviceguard/protocol.json'))
    if out.exists():
        if not args.resume or (out/'COMPLETION.json').exists():
            raise RuntimeError(f'Refusing to overwrite an existing {phase} execution: {out}')
        previous = json.loads((out/'RUN_START.json').read_text())
        assert all(previous[k] == v for k,v in current.items()), 'Resume cannot change sources, seeds, or environment'
    else:
        out.mkdir(parents=True)
        dump(out/'RUN_START.json', current | dict(started_utc=datetime.now(timezone.utc).isoformat(),
              command=sys.argv, no_repeated_final_samples=True), exclusive=True)
    started = time.perf_counter()
    try:
        for seed in seeds:
            checkpoint = out/'checkpoints'/str(seed)
            if checkpoint.exists():
                completed = checkpoint/'COMPLETION.json'
                if completed.exists():
                    record = json.loads(completed.read_text())
                    assert all(sha(checkpoint/name) == value for name,value in record['sha256'].items())
                    continue
                raise RuntimeError(f'Incomplete checkpoint requires preserved failure review: {checkpoint}')
            checkpoint.mkdir(parents=True)
            tick = time.perf_counter()
            result = study_seed(seed, c, rates, responses=['heterogeneous'] if phase == 'smoke' else None)
            for key, values in result.items():
                frame = pd.DataFrame(values)
                frame.to_csv(checkpoint/(key+'.csv.gz'), index=False, float_format='%.17g', compression='gzip')
            seconds = time.perf_counter()-tick
            dump(checkpoint/'COMPLETION.json', dict(seed=seed, seconds=seconds,
                 counts={k:len(v) for k,v in result.items()},
                 sha256={p.name:sha(p) for p in sorted(checkpoint.glob('*.csv.gz'))}), exclusive=True)
            dump(out/'PROGRESS.json', dict(completed_seeds=[int(p.name) for p in (out/'checkpoints').iterdir()
                  if (p/'COMPLETION.json').exists()], last_seed=seed, seconds=seconds))
            print(f'{phase} seed={seed} seconds={seconds:.2f} metrics={len(result["per_seed"])}', flush=True)
        combined = pd.concat([pd.read_csv(out/'checkpoints'/str(seed)/'per_seed.csv.gz', keep_default_na=False) for seed in seeds], ignore_index=True)
        combined.to_csv(out/'per_seed.csv', index=False, float_format='%.17g')
        dump(out/'COMPLETION.json', dict(complete=True, seeds=seeds, seconds=time.perf_counter()-started,
              per_seed_sha256=sha(out/'per_seed.csv'), metric_rows=len(combined),
              completed_utc=datetime.now(timezone.utc).isoformat()), exclusive=True)
        if phase == 'development':
            choose_rate()
    except BaseException:
        dump(out/('FAILURE_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'),
             dict(traceback=traceback.format_exc(), source_sha256=sources()))
        raise


if __name__ == '__main__':
    main()
