from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
from reference import ROOT, original, v4
from methods import run_stream
from oracle import KnownLaw, controlled_track

HERE = Path(__file__).resolve().parent
FILES = ['reference.py', 'oracle.py', 'local_loss.py', 'methods.py', 'run.py', 'protocol.json', 'test_methods.py']
DEPS = ['v6/twinresolve/methods.py', 'v6/twinresolve/tails.py', 'v5/twinresolve/methods.py',
    'v4/twinresolve/methods.py', 'v3/twinresolve/methods.py', 'v2/twinresolve/methods.py',
    'physical_twin/twin.py', 'data/appliances_energy.csv']


def source_hashes():
    return dict(files={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in FILES},
        dependencies={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in DEPS})


def pair_summary(frame, cfg):
    rows = []
    metrics = ['mean_interval_score', 'coverage', 'mean_width', 'hint_tangent_mse',
        'mean_weight_l1_vs_gaussian', 'mean_endpoint_abs_vs_gaussian']
    for (track, scenario), g in frame.groupby(['track', 'scenario']):
        pairs = [('gradient_endpoint', b, 'deployable_30') for b in ['gradient_gaussian', 'gradient_geometry']]
        pairs += [('gradient_endpoint', b, '') for b in ['gradient_brier', 'gradient_matured', 'fixed_support', 'mix_uniform']]
        if track != 'uci_energy_with_simulated_releases':
            pairs += [('gradient_conditional_oracle', b, 'oracle_20') for b in ['gradient_gaussian', 'fixed_support']]
            pairs += [('gradient_endpoint', 'gradient_conditional_oracle', '')]
        for candidate, control, family in pairs:
            a = g[g.method == candidate].set_index('seed'); b = g[g.method == control].set_index('seed')
            for metric in metrics:
                d = (a[metric]-b[metric]).sort_index().dropna().to_numpy(); n = len(d)
                if not n:
                    continue
                half = float(t.ppf(.975, n-1)*d.std(ddof=1)/np.sqrt(n)) if n > 1 else np.nan
                pv = float(ttest_1samp(d, 0).pvalue) if n > 1 and d.std() > 0 else (1. if np.all(d == 0) else np.nan)
                control_mean = float(b[metric].mean()); difference = float(d.mean())
                relative = 100*difference/control_mean if control_mean != 0 else np.nan
                rows.append(dict(track=track, scenario=scenario, candidate=candidate, control=control, metric=metric,
                    candidate_mean=float(a[metric].mean()), control_mean=control_mean, mean_difference=difference,
                    relative_change_percent=relative, t95_lower=difference-half, t95_upper=difference+half, n=n,
                    lower_loss_seeds=int((d < -1e-12).sum()), ties=int((abs(d) <= 1e-12).sum()), p_t=pv,
                    primary_family=family if metric == 'mean_interval_score' else '',
                    practical_mean_improvement=bool(metric == 'mean_interval_score' and relative < -100*cfg['practical_improvement_fraction'])))
    out = pd.DataFrame(rows); out['p_holm_family'] = np.nan
    for family in ['deployable_30', 'oracle_20']:
        idx = out.index[out.primary_family == family].to_numpy()
        idx = idx[np.argsort(out.loc[idx, 'p_t'].fillna(1.).to_numpy(), kind='stable')]
        if len(idx):
            out.loc[idx, 'p_holm_family'] = np.minimum(1., np.maximum.accumulate(out.loc[idx, 'p_t'].fillna(1.).to_numpy()*(len(idx)-np.arange(len(idx)))))
    return out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path)
    p.add_argument('--debug', action='store_true'); p.add_argument('--lock', action='store_true')
    args = p.parse_args(); cfg = json.loads((HERE/'protocol.json').read_text()); hashes = source_hashes()
    if args.lock:
        path = HERE/'protocol_lock.json'
        if path.exists():
            raise RuntimeError('lock already exists')
        path.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(), **hashes), indent=2)+'\n')
        print('Protocol locked'); return
    if args.output is None:
        p.error('--output is required for execution')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    if args.debug:
        lock = dict(status='debug excluded from final', **hashes)
        cfg = cfg | dict(tail_refit_period=32, tail_minimum=20, controlled_calibration_n=100, controlled_test_n=160)
    else:
        lock = json.loads((HERE/'protocol_lock.json').read_text())
        assert hashes['files'] == lock['files'] and hashes['dependencies'] == lock['dependencies'], 'locked source changed'
    (out/'execution_lock.json').write_text(json.dumps(dict(started_utc=datetime.now(timezone.utc).isoformat(), **lock), indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(cfg, indent=2)+'\n')
    seeds = [cfg['debug_seed']] if args.debug else cfg['seeds']
    scenarios = ['independent', 'duplicate'] if args.debug else cfg['scenarios']
    uci = original.uci_track(ROOT/'data/appliances_energy.csv')
    uci[5].to_csv(out/'uci_fixed_base_predictions.csv', index=False)
    (out/'data_metadata.json').write_text(json.dumps(uci[4], indent=2)+'\n')
    destinations = [[] for _ in range(7)]; started = time.perf_counter()
    for seed in seeds:
        for tid, track in enumerate(['known_gaussian', 'known_skew_mixture', 'uci_energy_with_simulated_releases']):
            if track == 'uci_energy_with_simulated_releases':
                cal, y, scale, centers = uci[:4]; law_args = None
                if args.debug:
                    y, centers = y[:160], centers[:160]
            else:
                cal, y, law_args = controlled_track(seed+cfg['synthetic_seed_offset'], track, cfg)
                scale, centers = 1., None
            for scenario in scenarios:
                cr, releases = v4.make_releases(cal, y, cfg['revision_rng_offset']+seed+tid*10000, cfg, scenario)
                law = KnownLaw(**law_args, scenario=scenario, test_n=len(y),
                    shock_fraction=cfg['shock_fraction'], release_bias=cfg['release_bias']) if law_args else None
                parts = run_stream(cal, cr, y, releases, cfg, scale, centers, law,
                    keep=seed == seeds[0] and scenario == 'independent')
                keys = dict(seed=seed, track=track, scenario=scenario)
                for dst, records in zip(destinations, parts[:7]):
                    dst.extend(keys | row for row in records)
        print(f'Twin v7 seed {seed} complete', flush=True)
    filenames = ['per_seed.csv', 'hint_stage_diagnostics.csv', 'common_reference_tail_diagnostics.csv',
        'issuance_first_seed.csv', 'weights_first_seed.csv', 'events_first_seed.csv', 'fit_diagnostics.csv']
    for name, records in zip(filenames, destinations):
        pd.DataFrame(records).to_csv(out/name, index=False)
    frame = pd.DataFrame(destinations[0]); paired = pair_summary(frame, cfg)
    paired.to_csv(out/'paired_comparisons.csv', index=False)
    metrics = ['mean_interval_score', 'coverage', 'mean_width', 'hint_tangent_mse', 'tail_training_rows',
        'tail_fit_calls', 'tail_optimizer_iterations', 'mean_weight_l1_vs_gaussian', 'mean_endpoint_abs_vs_gaussian']
    agg = frame.groupby(['track', 'scenario', 'method'])[metrics].agg(['mean', 'std']).reset_index()
    agg.columns = ['_'.join(x for x in col if x) if isinstance(col, tuple) else col for col in agg.columns]
    agg.to_csv(out/'aggregate.csv', index=False)
    checks = {c: float(frame[c].max()) for c in ['ledger_error', 'drained_ledger_error', 'policy_ledger_error',
        'issued_interval_error', 'jensen_violation', 'support_violation_rate']}
    assert max(checks.values()) < 1e-7, checks
    fit = pd.DataFrame(destinations[6])
    families = {name: int((paired.primary_family == name).sum()) for name in ['deployable_30', 'oracle_20']}
    if not args.debug:
        assert families == {'deployable_30': 30, 'oracle_20': 20}, families
    summary = dict(status='debug' if args.debug else 'complete', rows=len(frame), seeds=seeds, checks=checks,
        elapsed_seconds=time.perf_counter()-started, primary_families=families,
        all_releases_simulated=True, uci_reused_holdout=True, true_oracle_on_uci=False,
        oracle_is_evaluation_only=True, no_new_coverage_or_regret_guarantee=True,
        tail_fit_calls=len(fit), accepted_fits=int(fit.accepted.sum()) if len(fit) else 0,
        max_iteration_fits=int((fit.status == 1).sum()) if len(fit) else 0)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
