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
from methods import v4, v3, original, run_stream

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def paired(frame, cfg):
    comparisons = []
    for eta in cfg['mixture_etas']:
        tag = str(eta).replace('.', 'p')
        pairs = [(f'gradient_{f}_eta{tag}', f'score_{f}_eta{tag}') for f in ['matured', 'prior', 'one', 'joint']]
        for objective in ['score', 'gradient']:
            pairs += [(f'{objective}_joint_eta{tag}', f'{objective}_{f}_eta{tag}') for f in ['matured', 'prior', 'one']]
            pairs += [(f'{objective}_joint_eta{tag}', f) for f in ['fixed_support', 'mix_uniform']]
        for (track, scenario), group in frame.groupby(['track', 'scenario']):
            for candidate, control in pairs:
                a = group[group.method == candidate].set_index('seed')
                b = group[group.method == control].set_index('seed')
                for metric in ['mean_interval_score', 'coverage', 'mean_width', 'coverage_error_abs', 'rolling_120_coverage_min']:
                    delta = (a[metric]-b[metric]).sort_index().to_numpy()
                    n = len(delta)
                    half = t.ppf(.975, n-1)*delta.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan
                    comparisons.append(dict(track=track, scenario=scenario, eta=eta, candidate=candidate, control=control,
                                            metric=metric, mean_difference=float(delta.mean()),
                                            t95_lower=float(delta.mean()-half), t95_upper=float(delta.mean()+half),
                                            n=n, negative_differences=int((delta < -1e-12).sum()),
                                            ties=int((abs(delta) <= 1e-12).sum())))
    return pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT/'data/appliances_energy.csv')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((HERE/'protocol.json').read_text())
    files = ['protocol.json', 'methods.py', 'run.py', 'test_methods.py']
    hashes = {f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in files}
    dependencies = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [ROOT/'v4/twinresolve/methods.py', ROOT/'v3/twinresolve/methods.py',
                              ROOT/'v2/twinresolve/methods.py', ROOT/'physical_twin/twin.py']}
    if not args.debug:
        lock = json.loads((HERE/'protocol_lock.json').read_text())
        assert lock['sha256'] == hashes, 'source changed after protocol lock'
        assert lock['dependency_sha256'] == dependencies, 'read-only dependency changed'
    else:
        lock = dict(status='debug; excluded from final results', sha256=hashes, dependency_sha256=dependencies)
    (out/'execution_lock.json').write_text(json.dumps(lock | dict(started_utc=datetime.now(timezone.utc).isoformat(),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest()), indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(cfg, indent=2)+'\n')
    start = time.perf_counter()
    seeds = [99103] if args.debug else cfg['seeds']
    scenarios = ['independent', 'duplicate'] if args.debug else cfg['scenarios']
    uci = original.uci_track(args.data)
    uci[5].to_csv(out/'uci_fixed_base_predictions.csv', index=False)
    (out/'data_metadata.json').write_text(json.dumps(uci[4], indent=2)+'\n')
    all_rows, issues, weights, stages, events, effects = [], [], [], [], [], []
    for seed in seeds:
        tracks = {'synthetic_dynamics': original.synthetic_track(seed+cfg['synthetic_seed_offset'], cfg['release_lags'][-1]),
                  'synthetic_nonnegative': v3.nonnegative_track(seed+cfg['synthetic_seed_offset'], cfg),
                  'uci_energy_with_simulated_releases': uci[:4]}
        for tid, (track, values) in enumerate(tracks.items()):
            cal, y, scale, centers = values
            if args.debug:
                y = y[:100]
                centers = centers[:100] if centers is not None else None
            for scenario in scenarios:
                cr, releases = v4.make_releases(cal, y, cfg['revision_rng_offset']+seed+tid*10000, cfg, scenario)
                records = run_stream(cal, cr, y, releases, cfg, scale, centers,
                                     keep=seed == seeds[0] and scenario == 'independent')
                keys = dict(seed=seed, track=track, scenario=scenario)
                for target, source in zip([all_rows, issues, weights, stages, events, effects], records[:6]):
                    target.extend(keys | value for value in source)
        print(f'Twin v5 seed {seed} complete', flush=True)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(out/'per_seed.csv', index=False)
    metrics = [c for c in frame.select_dtypes(include='number') if c not in ['seed', 'eta']]
    agg = frame.groupby(['track', 'scenario', 'method'])[metrics].agg(['mean', 'std']).reset_index()
    agg.columns = ['_'.join(str(x) for x in c if x) if isinstance(c, tuple) else c for c in agg.columns]
    agg.to_csv(out/'aggregate.csv', index=False)
    paired(frame, cfg).to_csv(out/'paired_comparisons.csv', index=False)
    for filename, records in [('issuance_first_seed.csv', issues), ('weights_first_seed.csv', weights),
                              ('hint_stage_diagnostics.csv', stages), ('events_first_seed.csv', events),
                              ('objective_effects.csv', effects)]:
        pd.DataFrame(records).to_csv(out/filename, index=False)
    checks = {c: float(frame[c].max()) for c in ['ledger_error', 'drained_ledger_error', 'policy_ledger_error',
                                                'issued_interval_error', 'jensen_violation', 'support_violation_rate']}
    for key, value in checks.items():
        assert value < 1e-7, (key, value)
    duplicate = frame[frame.scenario == 'duplicate']
    dup_errors = []
    for eta in cfg['mixture_etas']:
        tag = str(eta).replace('.', 'p')
        for objective in ['score', 'gradient']:
            wide = duplicate[duplicate.method.isin([f'{objective}_{f}_eta{tag}' for f in ['one', 'joint']])].pivot(
                index=['seed', 'track'], columns='method', values='mean_interval_score')
            dup_errors.append(float(np.max(abs(wide.iloc[:, 0]-wide.iloc[:, 1]))))
    checks['duplicate_joint_one_score_difference'] = max(dup_errors)
    assert max(dup_errors) < 1e-7
    summary = dict(status='debug' if args.debug else 'complete', rows=len(frame), seeds=seeds,
                   checks=checks, elapsed_seconds=time.perf_counter()-start, uci_reused_holdout=True,
                   all_releases_simulated=True, final_labels_before_lag_accessible=False,
                   new_coverage_or_regret_guarantee=False, primary_eta=cfg['primary_eta'],
                   retrospective_hints_cross_objective_mse_comparable=False,
                   no_post_mixture_nonlinear_calibration=True)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
