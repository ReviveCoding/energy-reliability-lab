"""Registered full-budget TwinResolve-Interval streams and once-only final."""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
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
import numpy as np
import pandas as pd
from methods import (ROOT, v12, v4, frozen_experts, fit_parameters, delayed_aggregate,
                     native_metrics, recovery_time, TAIL_METHODS, tail_constrained)
import external

HERE = Path(__file__).resolve().parent
ART = ROOT / 'artifacts/v15/twin'
RATES = [.03, .1]
KINDS = ['ew', 'fixed_share', 'optimistic']


def utc():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value, exclusive=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x' if exclusive else 'w') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    return dict(python=platform.python_version(), threads=1, packages={name: importlib.metadata.version(name)
        for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib', 'threadpoolctl')})


def sources():
    files = list(HERE.glob('*.py')) + list(HERE.glob('*.json')) + [ROOT / 'plans/v15-twin-tail-constrained.md',
        ROOT / 'config/v15_seed_registry.json', ROOT / 'config/frozen_files.json', ROOT / 'docs/EXPERIMENT_CONTRACT.md',
        ROOT / 'config/v15_external_contract.json', ROOT / 'config/v15_external_eligibility.json',
        ROOT / 'v14/twin/methods.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def registry():
    return json.loads((ROOT / 'config/v15_seed_registry.json').read_text())['twinresolve_interval']


def config():
    cfg = json.loads((ROOT / 'baseline/v12/twinresolve/protocol.json').read_text())
    return cfg | dict(direct_floor=.5, fixed_share=.01, update_clip=10., rates=RATES,
        candidate_kinds=KINDS, prior=[.7, .1, .1, .1], primary_family_size=2,
        phase_harm_tolerance=.01, tail_harm_tolerance=.01, version='15.0',
        tail_windows=[48, 144], tail_minimum=48, tail_refit_hours=24,
        tail_maximum_fraction=.5, tail_margin_fraction=.00125,
        tail_candidates=list(TAIL_METHODS),
        external_development_period='2016H2', external_final_period='2017H1')


def method_name(kind, rate, clipped=True):
    return kind + '_eta' + str(rate).replace('.', 'p') + ('' if clipped else '_unclipped')


def candidates():
    return [(method_name(k, r), k, r, True) for r in RATES for k in KINDS] + [
        (method_name('fixed_share', r, False), 'fixed_share', r, False) for r in RATES]


def cases(seed, cfg, tracks, smoke=False):
    for rho in cfg['rhos']:
        c = dict(cfg, controlled_test_n=cfg['controlled_test_n'] + cfg['warmup_origins'])
        cal, y, _ = v12.future9.controlled_data(seed, rho, c)
        yield dict(track='controlled', condition=f'rho_{rho:g}', cal=cal, y=y, scale=1., centers=None)
        if smoke:
            break
    for case in tracks[:1] if smoke else tracks:
        if smoke:
            case = dict(case, y=case['y'][:624], centers=case['centers'][:624])
        yield case


def study(seed, cfg, tracks, ck, smoke=False):
    rows, phases, optimizer, gate_rows, fits, diagnostics, tail_gates = [], [], [], [], [], [], []
    for did, case in enumerate(cases(seed, cfg, tracks, smoke)):
        case_tick = time.perf_counter()
        cal, y, scale, centers = (case[k] for k in ('cal', 'y', 'scale', 'centers'))
        params, fitting = fit_parameters(cal, cfg)
        fits.extend(dict(seed=seed, track=case['track'], condition=case['condition'], **r) for r in fitting)
        for scenario in cfg['scenarios']:
            cr, releases = v4.make_releases(cal, y, seed + cfg['revision_rng_offset'] + did * 10000, cfg, 'independent')
            shock = cfg['warmup_origins'] + (len(y) - cfg['warmup_origins']) // 2
            if scenario == 'release_bias_shift':
                releases[shock:] += cfg['release_bias']
            result = frozen_experts(cal, y, scale, centers, releases, cr, cfg, params)
            key = dict(seed=seed, track=case['track'], condition=case['condition'], scenario=scenario)
            optimizer.extend(key | r for r in result['optim'])
            gate_rows.extend(key | r for r in result['gates'])
            yn = result['y_native']; native_releases = releases * scale + result['center'][:, None]
            bounds = dict(result['bounds']); weights = {}; learner_results = {}
            reference = max(float(np.nanstd(cal)) * scale, 1e-6)
            for name, kind, rate, clipped in candidates():
                agg = delayed_aggregate(result['bank'], yn, native_releases, cfg, rate, kind, reference, clipped)
                bounds[name] = agg['bounds']; weights[name] = agg['weights']; learner_results[name] = agg
            tail_results = {}
            for name in TAIL_METHODS:
                agg = tail_constrained(bounds['latent_direct'], bounds['settled_global'], yn, cfg, name)
                bounds[name] = agg['bounds']; tail_results[name] = agg
                tail_gates.extend(key | dict(method=name, **row) for row in agg['gate_log'])
            warm = cfg['warmup_origins']; yy = yn[warm:]
            windows = [('first120', 0, min(120, len(yy))), ('later', min(120, len(yy)), len(yy)),
                       ('first_half', 0, len(yy) // 2), ('second_half', len(yy) // 2, len(yy))]
            windows += [(f'block_{lo}_{min(lo+120,len(yy))}', lo, min(lo + 120, len(yy))) for lo in range(0, len(yy), 120)]
            for name, q in bounds.items():
                qq = q[warm:]
                diag = dict(mean_direct_weight=float(weights[name][warm:, 0].mean()) if name in weights else float(name == 'latent_direct'),
                            correction_activity=float(np.any(np.abs(qq - bounds['latent_direct'][warm:]) > 1e-12, axis=1).mean()))
                if name in tail_results:
                    diag['mean_direct_weight'] = float((1. - tail_results[name]['endpoint_fractions'][warm:]).mean())
                rows.append(key | dict(method=name, **diag, **native_metrics(yy, qq, cfg['alpha'])))
                for phase, lo, hi in windows:
                    if hi > lo:
                        phases.append(key | dict(method=name, phase=phase, **native_metrics(yy[lo:hi], qq[lo:hi], cfg['alpha'])))
            for name, agg in learner_results.items():
                diagnostics.append(key | dict(method=name, matured_updates=len(agg['updates']),
                    missing_final_before_last_issue=int(np.sum(~np.isfinite(yn[warm:len(y)-24]))),
                    final_labels_pending_at_end=int(np.isfinite(yn[-24:]).sum()),
                    maximum_pending_hints=int(agg['n_hints'].max()),
                    min_direct_weight=float(agg['weights'][:, 0].min()),
                    mean_direct_weight=float(agg['weights'][warm:, 0].mean()),
                    recovery_delay_hours=recovery_time(agg['weights'], shock),
                    recovery_censored=bool(recovery_time(agg['weights'], shock) < 0),
                    update_clipped=not name.endswith('_unclipped'), evaluation_original_score=True))
            for name, agg in tail_results.items():
                fractions = agg['endpoint_fractions']
                dw = np.column_stack([1. - fractions.max(1), fractions.max(1)])
                recovery = recovery_time(dw, shock)
                diagnostics.append(key | dict(method=name, matured_updates=len(agg['updates']),
                    missing_final_before_last_issue=int(np.sum(~np.isfinite(yn[warm:len(y)-24]))),
                    final_labels_pending_at_end=int(np.isfinite(yn[-24:]).sum()),
                    maximum_pending_hints=0, min_direct_weight=float((1. - fractions).min()),
                    mean_direct_weight=float((1. - fractions[warm:]).mean()),
                    recovery_delay_hours=recovery, recovery_censored=bool(recovery < 0),
                    crossing_repairs=int(np.sum(agg['projection'] < 1.)),
                    lower_activity=float(np.mean(fractions[warm:, 0] > 0)),
                    upper_activity=float(np.mean(fractions[warm:, 1] > 0)),
                    update_clipped=False, evaluation_original_score=True))
            arrays = dict(y_native=yn, bank=result['bank'], releases_native=native_releases,
                          release_timing=np.asarray(result['timing'], int).reshape(-1, 4),
                          native_scale=np.asarray(scale), centers=result['center'],
                          reference_update_scale=np.asarray(reference), shock_clock=np.asarray(shock))
            arrays.update({'bounds__' + name: q for name, q in bounds.items()})
            for name, agg in learner_results.items():
                for field in ('weights', 'persistent', 'updates', 'max_hint_issue', 'max_hint_stage', 'n_hints'):
                    arrays[field + '__' + name] = agg[field]
            for name, w in result['gate_weights'].items():
                arrays['gate_strength__' + name] = w
            for name, agg in tail_results.items():
                for field in ('endpoint_fractions', 'proposal', 'updates', 'latest_matured_issue', 'matured_count', 'projection'):
                    arrays[field + '__' + name] = agg[field]
            np.savez_compressed(ck / (case['condition'] + '__' + scenario + '.npz'), **arrays)
        print(f'  case={case["condition"]} calendar={len(y)-24} seconds={time.perf_counter()-case_tick:.2f}', flush=True)
    for name, data in [('per_seed', rows), ('phase_per_seed', phases), ('optimizer', optimizer),
                        ('gate_decisions', gate_rows), ('fits', fits), ('diagnostics', diagnostics), ('tail_gates', tail_gates)]:
        pd.DataFrame(data).to_csv(ck / (name + '.csv.gz'), index=False, float_format='%.17g', compression='gzip')
    return dict(metric_rows=len(rows), phase_rows=len(phases), optimizer_fits=len(optimizer),
                optimizer_failures=sum(not r['success'] for r in optimizer))


def choose():
    data = pd.read_csv(ART / 'development/per_seed.csv')
    phase = pd.read_csv(ART / 'development/phase_per_seed.csv')
    eligible_names = list(TAIL_METHODS)
    rows = []
    for name in eligible_names:
        record = dict(method=name)
        ratios = []
        phase_ratios, tails = [], []
        observed_phases = True
        for track in ('controlled', 'external'):
            d = data[data.track == track].groupby('method').mean(numeric_only=True)
            ratio = float(d.loc[name, 'mean_interval_score'] / d.loc['latent_direct', 'mean_interval_score'])
            record[track + '_score_ratio'] = ratio; ratios.append(ratio)
            for tail in ('lower_tail_penalty', 'upper_tail_penalty'):
                tr = float(d.loc[name, tail] / max(d.loc['latent_direct', tail], 1e-12))
                record[track + '_' + tail + '_ratio'] = tr; tails.append(tr)
            for label in ('first120', 'later'):
                cells = phase[(phase.track == track) & (phase.phase == label) & phase.method.isin([name, 'latent_direct'])]
                complete = bool(len(cells) and (cells.n_observed > 0).all() and np.isfinite(cells.mean_interval_score).all())
                observed_phases = observed_phases and complete
                d = cells.groupby('method').mean(numeric_only=True)
                pr = float(d.loc[name, 'mean_interval_score'] / d.loc['latent_direct', 'mean_interval_score']) if complete else None
                record[track + '_' + label + '_ratio'] = pr
                if complete:
                    phase_ratios.append(pr)
        record.update(objective=float(np.mean(ratios)), every_required_phase_observed=observed_phases,
            eligible=bool(observed_phases and max(ratios) <= 1. + 1e-12 and
            max(phase_ratios) <= 1.01 and max(tails) <= 1.01))
        rows.append(record)
    pool = [r for r in rows if r['eligible']] or rows
    order = {'tail_outward': 0, 'tail_lower_only': 1, 'tail_separate': 2}
    best = min(pool, key=lambda r: (round(r['objective'], 14), order[r['method']]))
    selection = dict(selected_method=best['method'], development_eligible=best['eligible'],
        scores=rows, development_results_sha256=sha(ART / 'development/per_seed.csv'),
        selected_utc=utc(), final_target_values_read=False, final_seeds_evaluated=False,
        default_until_all_gates_pass='latent_direct', rule='minimum eligible equal-track macro relative score; diagnostic minimum if none eligible')
    dump(ART / 'selected_parameters.json', selection, exclusive=True)
    return selection


def lock():
    selected = json.loads((ART / 'selected_parameters.json').read_text())
    for stage in ('development', 'selection'):
        c = json.loads((ART / stage / 'COMPLETION.json').read_text())
        assert c['complete'] and c['seeds'] == registry()[stage]
        v = json.loads((ART / stage / 'independent_verification.json').read_text())
        assert v['verified']
    tests = [subprocess.run([sys.executable, '-B', str(HERE / name)], cwd=ROOT, capture_output=True, text=True)
             for name in ('test_contracts.py', 'test_verifier.py')]
    (ART / 'prelock_tests.txt').write_text('\n'.join(test.stdout + test.stderr for test in tests))
    if any(test.returncode for test in tests):
        raise RuntimeError('prelock tests failed')
    baseline = subprocess.run([sys.executable, '-B', str(ROOT / 'start.py'), '--check'], cwd=ROOT, capture_output=True, text=True, check=True)
    prep = ART / 'prepared_development'
    dump(ART / 'protocol_lock.json', dict(locked_utc=utc(), source_sha256=sources(), environment=environment(),
        selected_parameters=selected, selected_parameters_sha256=sha(ART / 'selected_parameters.json'),
        seed_registry=registry(), frozen_config=config(), baseline_check=baseline.stdout.strip(),
        baseline_protocol_sha256=sha(ROOT / 'baseline/v12/twinresolve/protocol.json'),
        prepared_development_sha256={str(p.relative_to(ART)): sha(p) for p in sorted(prep.iterdir()) if p.is_file()},
        external_csv_sha256=external.CONTRACT['csv_sha256'], final_targets_untouched=True, final_seeds_untouched=True,
        primary_family=['selected_vs_direct_controlled', 'selected_vs_direct_external'],
        final_gate='root review before the once-only final command', exact_v13_replay='PENDING_MISSING_SOURCE'), exclusive=True)
    print('Locked Twin code, parameters, dependencies, baseline, seeds, preparation and external source.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['smoke', 'development', 'selection', 'lock', 'final'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--confirm-locked-final', action='store_true')
    parser.add_argument('--csv', type=Path, default=ROOT.parent / 'external_opsd/household_data_60min_singleindex.csv')
    args = parser.parse_args(); ART.mkdir(parents=True, exist_ok=True)
    if args.phase == 'lock':
        lock(); return
    cfg = config(); phase = args.phase; final = phase == 'final'
    if phase in ('selection', 'final') and not (ART / 'selected_parameters.json').exists():
        raise RuntimeError('selection requires completed development and a chosen candidate')
    if final:
        if not args.confirm_locked_final:
            raise RuntimeError('final requires root readiness review and explicit locked-final command')
        locked = json.loads((ART / 'protocol_lock.json').read_text())
        assert sources() == locked['source_sha256'] and environment() == locked['environment']
        assert sha(ART / 'selected_parameters.json') == locked['selected_parameters_sha256']
        assert all(sha(ART / name) == value for name, value in locked['prepared_development_sha256'].items())
    seeds = registry()['debug'][:1] if phase == 'smoke' else registry()[phase]
    out = ART / phase
    current = dict(phase=phase, seeds=seeds, source_sha256=sources(), environment=environment(), config=cfg,
                   external_csv_sha256=sha(args.csv), baseline_protocol_sha256=sha(ROOT / 'baseline/v12/twinresolve/protocol.json'))
    if out.exists():
        if not args.resume or (out / 'COMPLETION.json').exists():
            raise RuntimeError('refusing to repeat or overwrite this execution')
        previous = json.loads((out / 'RUN_START.json').read_text())
        assert all(previous[k] == v for k, v in current.items()), 'resume cannot change code, protocol, or seeds'
    else:
        out.mkdir(parents=True)
        dump(out / 'RUN_START.json', current | dict(started_utc=utc(), command=sys.argv,
             no_repeated_final_samples=True, heldout_target_access_begins_after_this_receipt=final), exclusive=True)
    tick = time.perf_counter()
    try:
        tracks = external.prepare(args.csv, ART / ('prepared_final' if final else 'prepared_development'), final=final, locked=final)
        for seed in seeds:
            ck = out / 'checkpoints' / str(seed)
            if ck.exists():
                if (ck / 'COMPLETION.json').exists():
                    marker = json.loads((ck / 'COMPLETION.json').read_text())
                    assert all(sha(ck / name) == value for name, value in marker['sha256'].items())
                    continue
                raise RuntimeError('incomplete seed checkpoint requires preserved failure review')
            ck.mkdir(parents=True); seed_tick = time.perf_counter()
            counts = study(seed, cfg, tracks, ck, smoke=phase == 'smoke')
            dump(ck / 'COMPLETION.json', dict(seed=seed, seconds=time.perf_counter() - seed_tick, counts=counts,
                sha256={p.name: sha(p) for p in sorted(ck.iterdir()) if p.is_file()}), exclusive=True)
            dump(out / 'PROGRESS.json', dict(last_seed=seed, elapsed_seconds=time.perf_counter() - tick,
                completed_seeds=[int(p.name) for p in (out / 'checkpoints').iterdir() if (p / 'COMPLETION.json').exists()]))
            print(f'{phase} seed={seed} seconds={time.perf_counter()-seed_tick:.2f} metrics={counts["metric_rows"]}', flush=True)
        for table in ('per_seed', 'phase_per_seed', 'diagnostics'):
            pd.concat([pd.read_csv(out / 'checkpoints' / str(seed) / (table + '.csv.gz')) for seed in seeds], ignore_index=True).to_csv(
                out / (table + '.csv'), index=False, float_format='%.17g')
        dump(out / 'COMPLETION.json', dict(complete=True, seeds=seeds, completed_utc=utc(), seconds=time.perf_counter() - tick,
            per_seed_sha256=sha(out / 'per_seed.csv'), phase_per_seed_sha256=sha(out / 'phase_per_seed.csv'),
            source_sha256=sources(), environment=environment()), exclusive=True)
        if phase == 'development':
            print(json.dumps(choose(), indent=2), flush=True)
    except BaseException:
        dump(out / ('FAILURE_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '.json'),
             dict(traceback=traceback.format_exc(), source_sha256=sources(), time=utc()))
        raise


if __name__ == '__main__':
    main()
