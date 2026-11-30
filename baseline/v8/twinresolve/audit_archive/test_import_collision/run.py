from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, json, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp, binomtest
from reference import ROOT, original, v4, v3, v2
from methods import run_stream
from oracle import KnownLaw, controlled_track

HERE = Path(__file__).resolve().parent
FILES = ['reference.py', 'oracle.py', 'local_loss.py', 'methods.py', 'run.py', 'protocol.json', 'test_methods.py']
DEPS = ['v7/twinresolve/methods.py', 'v6/twinresolve/methods.py', 'v6/twinresolve/tails.py',
        'v5/twinresolve/methods.py', 'v4/twinresolve/methods.py', 'v3/twinresolve/methods.py',
        'v2/twinresolve/methods.py', 'physical_twin/twin.py', 'data/appliances_energy.csv']
NUMERICAL_FILES = ['per_seed.csv', 'hint_stage_diagnostics.csv', 'common_reference_tail_diagnostics.csv',
                   'issuance_first_seed.csv', 'weights_first_seed.csv', 'events_first_seed.csv',
                   'fit_diagnostics.csv', 'arrival_metric_first_seed.csv', 'phase_per_seed.csv']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    return dict(files={f: sha(HERE/f) for f in FILES}, dependencies={f: sha(ROOT/f) for f in DEPS})


def summary(a, b, keys, family=''):
    a, b = a.sort_index(), b.sort_index()
    assert a.index.equals(b.index), 'paired seeds differ'
    d = (a-b).to_numpy(); n = len(d)
    se = d.std(ddof=1)/np.sqrt(n) if n > 1 else np.nan
    half = float(t.ppf(.975, n-1)*se) if n > 1 else np.nan
    pv = float(ttest_1samp(d, 0).pvalue) if n > 1 and d.std() > 0 else (1. if np.all(d == 0) else np.nan)
    better, worse = int((d < -1e-12).sum()), int((d > 1e-12).sum())
    ps = float(binomtest(better, better+worse, .5).pvalue) if better+worse else 1.
    dm, bm = float(d.mean()), float(b.mean())
    return dict(**keys, candidate_mean=float(a.mean()), control_mean=bm, mean_difference=dm,
        relative_change_percent=100*dm/bm if bm else np.nan, t95_lower=dm-half, t95_upper=dm+half,
        n=n, lower_loss_seeds=better, higher_loss_seeds=worse, ties=n-better-worse,
        p_t=pv, p_sign=ps, primary_family=family)


def holm(frame, family_col='primary_family'):
    for pcol in ['p_t', 'p_sign']:
        outcol = pcol+'_holm_family'; frame[outcol] = np.nan
        for fam in sorted(set(frame[family_col])-{''}):
            ids = frame.index[frame[family_col] == fam].to_numpy()
            ids = ids[np.argsort(frame.loc[ids, pcol].fillna(1.).to_numpy(), kind='stable')]
            frame.loc[ids, outcol] = np.minimum(1., np.maximum.accumulate(
                frame.loc[ids, pcol].fillna(1.).to_numpy()*(len(ids)-np.arange(len(ids)))))
    return frame


def pair_summary(frame, cfg):
    rows = []
    metrics = ['mean_interval_score', 'coverage', 'mean_width', 'hint_tangent_mse',
               'mean_weight_l1_vs_gaussian', 'mean_endpoint_abs_vs_gaussian']
    for (track, target, scenario), g in frame.groupby(['track', 'target_condition', 'scenario']):
        pairs = [('gradient_arrival', b) for b in ['gradient_endpoint', 'gradient_gaussian', 'gradient_matured', 'fixed_support']]
        if track != 'uci_energy_with_simulated_releases':
            pairs += [('gradient_conditional_oracle', b) for b in ['gradient_prior_oracle', 'gradient_gaussian', 'fixed_support', 'gradient_matured']]
        for cand, ctrl in pairs:
            a = g[g.method == cand].set_index('seed'); b = g[g.method == ctrl].set_index('seed')
            for metric in metrics:
                aa, bb = a[metric].dropna(), b[metric].dropna()
                if len(aa) and aa.index.equals(bb.index):
                    rows.append(summary(aa, bb, dict(track=track, target_condition=target, scenario=scenario,
                        candidate=cand, control=ctrl, metric=metric)))
    return pd.DataFrame(rows)


def primary_summary(frame, cfg):
    rows = []
    controlled = frame.track != 'uci_energy_with_simulated_releases'
    specs = [
        ('controlled_8cell_macro', controlled, 'gradient_arrival', 'gradient_endpoint', 'deployable_macro_3'),
        ('controlled_8cell_macro', controlled, 'gradient_arrival', 'gradient_gaussian', 'deployable_macro_3'),
        ('uci_2cell_macro', ~controlled, 'gradient_arrival', 'gradient_gaussian', 'deployable_macro_3')]
    for target in cfg['target_conditions']:
        for ctrl in ['gradient_prior_oracle', 'gradient_gaussian']:
            specs.append((target+'_4cell_macro', controlled & (frame.target_condition == target),
                          'gradient_conditional_oracle', ctrl, 'oracle_information_macro_4'))
    for scope, mask, cand, ctrl, family in specs:
        selected = frame[mask]
        expected = 8 if scope == 'controlled_8cell_macro' else 2 if scope == 'uci_2cell_macro' else 4
        grain = ['seed', 'track', 'target_condition', 'scenario', 'method']
        assert not selected.duplicated(grain).any(), 'duplicate seed-condition-method grain'
        for method in (cand, ctrl):
            counts = selected[selected.method == method].groupby('seed').size()
            assert set(counts.index) == set(frame.seed.unique()), 'macro has missing seed or method'
            assert bool((counts == expected).all()), 'macro has missing or extra condition'
        a = selected[selected.method == cand].groupby('seed').mean_interval_score.mean()
        b = selected[selected.method == ctrl].groupby('seed').mean_interval_score.mean()
        row = summary(a, b, dict(scope=scope, candidate=cand, control=ctrl, metric='mean_interval_score'), family)
        row['practical_mean_improvement'] = row['relative_change_percent'] < -100*cfg['practical_improvement_fraction']
        rows.append(row)
    return holm(pd.DataFrame(rows))


def finish(out, cfg, seeds, started, debug):
    for name in NUMERICAL_FILES:
        parts = [out/'checkpoints'/str(seed)/name for seed in seeds]
        header = None
        with (out/name).open('wb') as dst:
            for path in parts:
                data = path.read_bytes()
                if data in (b'', b'\n'): continue
                first, _, body = data.partition(b'\n')
                if header is None:
                    header = first; dst.write(first+b'\n')
                assert first == header, f'checkpoint column mismatch {name}'
                dst.write(body)
    frame = pd.read_csv(out/'per_seed.csv', float_precision='round_trip')
    pair_summary(frame, cfg).to_csv(out/'paired_comparisons.csv', index=False)
    primary = primary_summary(frame, cfg); primary.to_csv(out/'primary_comparisons.csv', index=False)
    metrics = ['mean_interval_score', 'coverage', 'mean_width', 'hint_tangent_mse', 'tail_training_rows',
               'tail_fit_calls', 'tail_optimizer_iterations', 'mean_weight_l1_vs_gaussian', 'mean_endpoint_abs_vs_gaussian']
    agg = frame.groupby(['track', 'target_condition', 'scenario', 'method'])[metrics].agg(['mean', 'std']).reset_index()
    agg.columns = ['_'.join(x for x in col if x) if isinstance(col, tuple) else col for col in agg.columns]
    agg.to_csv(out/'aggregate.csv', index=False)
    checks = {c: float(frame[c].max()) for c in ['ledger_error', 'drained_ledger_error', 'policy_ledger_error',
              'issued_interval_error', 'jensen_violation', 'support_violation_rate']}
    assert max(checks.values()) < 1e-7, checks
    fit = pd.read_csv(out/'fit_diagnostics.csv')
    families = primary.primary_family.value_counts().to_dict()
    assert families == {'oracle_information_macro_4': 4, 'deployable_macro_3': 3}, families
    result = dict(status='debug' if debug else 'complete', rows=len(frame), seeds=seeds, checks=checks,
        elapsed_seconds=time.perf_counter()-started, primary_families=families, all_releases_simulated=True,
        uci_reused_holdout=True, true_oracle_on_uci=False, oracle_is_evaluation_only=True,
        no_new_coverage_or_regret_guarantee=True, tail_fit_calls=len(fit), accepted_fits=int(fit.accepted.sum()),
        max_iteration_fits=int((fit.status == 1).sum()), completed_checkpoints=len(seeds),
        numerical_csv_files=len(list(out.glob('*.csv'))))
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path)
    p.add_argument('--debug', action='store_true'); p.add_argument('--lock', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(); cfg = json.loads((HERE/'protocol.json').read_text()); hashes = source_hashes()
    if args.lock:
        path = HERE/'protocol_lock.json'
        if path.exists(): raise RuntimeError('lock already exists')
        path.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(), **hashes), indent=2)+'\n')
        print('Protocol locked'); return
    if args.output is None: p.error('--output is required')
    out = args.output.resolve()
    if args.debug:
        cfg = cfg | dict(tail_refit_period=32, tail_minimum=20, controlled_calibration_n=100, controlled_test_n=180)
        lock = dict(status='debug excluded from final', **hashes)
    else:
        lock = json.loads((HERE/'protocol_lock.json').read_text())
        assert hashes['files'] == lock['files'] and hashes['dependencies'] == lock['dependencies'], 'locked source changed'
    if args.resume:
        previous = json.loads((out/'execution_lock.json').read_text())
        assert previous['files'] == hashes['files'] and previous['dependencies'] == hashes['dependencies']
        assert json.loads((out/'protocol.json').read_text()) == cfg
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out/'execution_lock.json').write_text(json.dumps(dict(started_utc=datetime.now(timezone.utc).isoformat(), **lock), indent=2)+'\n')
        (out/'protocol.json').write_text(json.dumps(cfg, indent=2)+'\n')
    seeds = [cfg['debug_seed']] if args.debug else cfg['seeds']
    uci = original.uci_track(ROOT/'data/appliances_energy.csv')
    uci[5].to_csv(out/'uci_fixed_base_predictions.csv', index=False)
    (out/'data_metadata.json').write_text(json.dumps(uci[4], indent=2)+'\n')
    (out/'checkpoints').mkdir(exist_ok=True)
    started = time.perf_counter()
    for seed in seeds:
        checkpoint = out/'checkpoints'/str(seed)
        if checkpoint.exists():
            manifest = json.loads((checkpoint/'COMPLETE.json').read_text())
            assert manifest['seed'] == seed and manifest['hashes'] == {n: sha(checkpoint/n) for n in NUMERICAL_FILES}
            print(f'Twin v8 seed {seed} validated checkpoint', flush=True); continue
        destinations = [[] for _ in NUMERICAL_FILES]
        for tid, track in enumerate(['known_gaussian', 'known_skew_mixture', 'uci_energy_with_simulated_releases']):
            targets = ['observed_reused_holdout'] if tid == 2 else cfg['target_conditions']
            for target in targets:
                if tid == 2:
                    cal, y, scale, centers = uci[:4]; law_args = None
                    if args.debug: y, centers = y[:180], centers[:180]
                else:
                    cal, y, law_args = controlled_track(seed+cfg['synthetic_seed_offset'], track, cfg, target)
                    scale, centers = 1., None
                for scenario in cfg['scenarios']:
                    cr, releases = v4.make_releases(cal, y, cfg['revision_rng_offset']+seed+tid*10000, cfg, scenario)
                    law = KnownLaw(**law_args, scenario=scenario, test_n=len(y),
                        shock_fraction=cfg['shock_fraction'], release_bias=cfg['release_bias']) if law_args else None
                    keep = seed == seeds[0] and scenario == 'independent'
                    parts = run_stream(cal, cr, y, releases, cfg, scale, centers, law, keep=keep)
                    keys = dict(seed=seed, track=track, target_condition=target, scenario=scenario)
                    for dst, records in zip(destinations[:8], parts[:8]): dst.extend(keys | r for r in records)
                    for phase in range(4):
                        lo, hi = phase*len(y)//4, (phase+1)*len(y)//4
                        for name, bounds in parts[-1].items():
                            metric = v3._metrics(y[lo:hi], bounds[lo:hi], cfg['alpha'], scale, centers[lo:hi] if centers is not None else None)
                            destinations[8].append(keys | dict(method=name, phase=phase, n=hi-lo,
                                mean_interval_score=metric['mean_interval_score'], coverage=metric['coverage'],
                                mean_width=metric['mean_width']))
        tmp = checkpoint.with_name(checkpoint.name+'.in_progress')
        tmp.mkdir(exist_ok=False)
        for name, records in zip(NUMERICAL_FILES, destinations): pd.DataFrame(records).to_csv(tmp/name, index=False)
        (tmp/'COMPLETE.json').write_text(json.dumps(dict(seed=seed, hashes={n: sha(tmp/n) for n in NUMERICAL_FILES}), indent=2)+'\n')
        tmp.rename(checkpoint)
        print(f'Twin v8 seed {seed} complete', flush=True)
    finish(out, cfg, seeds, started, args.debug)


if __name__ == '__main__': main()
