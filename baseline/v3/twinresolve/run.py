from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import t
from methods import original, run_stream, nonnegative_track, make_revisions

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def comparisons(frame, pairs):
    rows = []
    for (track, scenario), g in frame.groupby(['track', 'scenario']):
        for candidate, control in pairs:
            a = g[g.method == candidate].set_index('seed')
            b = g[g.method == control].set_index('seed')
            for metric in ['mean_interval_score', 'coverage_error_abs', 'mean_width', 'coverage']:
                delta = (a[metric]-b[metric]).sort_index().to_numpy()
                n = len(delta)
                half = t.ppf(0.975, n-1)*delta.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan
                rows.append(dict(track=track, scenario=scenario, candidate=candidate, control=control,
                                 metric=metric, mean_difference=delta.mean(), t95_lower=delta.mean()-half,
                                 t95_upper=delta.mean()+half, wins=int((delta < -1e-12).sum()),
                                 ties=int((np.abs(delta) <= 1e-12).sum()), n=n))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=HERE/'results')
    parser.add_argument('--data', type=Path, default=ROOT/'data/appliances_energy.csv')
    parser.add_argument('--seed-limit', type=int, default=None, help='smoke check only')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'per_seed.csv').exists():
        raise FileExistsError('Use a fresh output directory')
    raw = (HERE/'protocol.json').read_bytes()
    cfg = json.loads(raw)
    original_lock = json.loads((HERE/'protocol_lock.json').read_text())
    assert hashlib.sha256(raw).hexdigest() == original_lock['protocol_sha256']
    lock = original_lock | {'execution_started_utc': datetime.now(timezone.utc).isoformat(),
                            'code_sha256': {f: hashlib.sha256((HERE/f).read_bytes()).hexdigest()
                                            for f in ['methods.py', 'run.py', 'test_methods.py']},
                            'uci_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest()}
    (out/'execution_lock.json').write_text(json.dumps(lock, indent=2)+'\n')
    (out/'protocol.json').write_bytes(raw)
    start = time.perf_counter()
    uci = original.uci_track(args.data)
    uci[5].to_csv(out/'uci_fixed_base_predictions.csv', index=False)
    (out/'data_metadata.json').write_text(json.dumps(uci[4], indent=2)+'\n')
    all_rows, all_issues, all_weights, all_events = [], [], [], []
    seeds = cfg['seeds'][:args.seed_limit]
    for seed in seeds:
        tracks = {'synthetic_dynamics': original.synthetic_track(seed+cfg['synthetic_seed_offset'], 24),
                  'synthetic_nonnegative': nonnegative_track(seed, cfg),
                  'uci_energy_with_simulated_releases': uci[:4]}
        for track_index, (track, (cal, y, scale, centers)) in enumerate(tracks.items()):
            for scenario in cfg['scenarios']:
                rng = np.random.default_rng(cfg['revision_rng_offset']+1000*track_index+seed)
                cr, rev = make_revisions(cal, y, rng, cfg, scenario)
                keep = seed == seeds[0] and scenario in ['learned_risk', 'biased_risk']
                rows, issues, weights, events = run_stream(cal, cr, y, rev, cfg, scenario, scale, centers, keep)
                keys = dict(seed=seed, track=track, scenario=scenario)
                all_rows.extend(keys | row for row in rows)
                all_issues.extend(keys | row for row in issues)
                all_weights.extend(keys | row for row in weights)
                all_events.extend(keys | row for row in events)
        print(f'Twin v3 seed {seed} complete', flush=True)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(out/'per_seed.csv', index=False)
    metrics = [c for c in frame.select_dtypes(include='number') if c != 'seed']
    aggregate = frame.groupby(['track','scenario','method'])[metrics].agg(['mean','std']).reset_index()
    aggregate.columns = ['_'.join(str(x) for x in c if x) if isinstance(c, tuple) else c for c in aggregate.columns]
    aggregate.to_csv(out/'aggregate.csv', index=False)
    comparisons(frame, cfg['primary_pairs']).to_csv(out/'paired_comparisons.csv', index=False)
    pd.DataFrame(all_issues).to_csv(out/'issuance_first_seed.csv', index=False)
    pd.DataFrame(all_weights).to_csv(out/'weights_first_seed.csv', index=False)
    pd.DataFrame(all_events).to_csv(out/'partial_resolution_first_seed.csv', index=False)
    checks = {c: float(frame[c].max()) for c in ['hint_ledger_error','finite_identity_error','drained_hint_error',
              'loss_ledger_error','drained_loss_error','known_lower_violations','jensen_violation','support_violation_rate']}
    for key, value in checks.items():
        assert value < (1e-7 if 'loss_error' in key or 'loss_ledger' in key else 1e-9), (key, value)
    summary = {'rows': len(frame), 'checks': checks, 'seeds': seeds,
               'elapsed_seconds': time.perf_counter()-start, 'protocol_sha256': lock['protocol_sha256'],
               'uci_reused_holdout': True, 'all_release_streams_simulated': True,
               'policy_count': len(cfg['policy_methods']), 'mixture_count': len(cfg['mixture_methods']),
               'units': {'synthetic_dynamics':'normalized residual', 'synthetic_nonnegative':'normalized physical target',
                         'uci_energy_with_simulated_releases':'Wh'}}
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
