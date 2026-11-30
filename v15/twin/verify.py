"""Independent original-score, timing and paired-statistics verification.

This module never imports the runtime, forecast, expert or aggregation modules.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/v15/twin'
METRIC = 'mean_interval_score'
TAIL_METHODS = ('tail_separate', 'tail_outward', 'tail_lower_only')
EXPECTED_METHODS = {'latent_direct', 'v12_common', 'v12_conditional', 'settled_global', 'settled_conditional',
    'lower_only', 'upper_only', 'ew_eta0p03', 'ew_eta0p1', 'fixed_share_eta0p03', 'fixed_share_eta0p1',
    'optimistic_eta0p03', 'optimistic_eta0p1', 'fixed_share_eta0p03_unclipped', 'fixed_share_eta0p1_unclipped',
    *TAIL_METHODS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def matched_cells(table, track, candidate, reference, metric, phase='all'):
    """Require every declared seed/domain/scenario, including empty windows."""
    grain = ['seed', 'condition', 'scenario']
    track_rows = table[table.track == track]
    expected = track_rows[grain].drop_duplicates().assign(join_key=1).merge(
        pd.DataFrame({'method': [candidate, reference], 'join_key': 1}), on='join_key').drop(columns='join_key')
    actual = track_rows if phase == 'all' else track_rows[track_rows.phase == phase]
    actual = actual[actual.method.isin([candidate, reference])][grain + ['method', 'n_observed', metric]]
    matched = expected.merge(actual, on=grain + ['method'], how='left', validate='one_to_one')
    missing = matched[(matched.n_observed.fillna(0) <= 0) | ~np.isfinite(matched[metric])]
    return matched, missing[grain + ['method']].to_dict('records')


def required_harm(table, track, phase, metric, candidate):
    matched, missing = matched_cells(table, track, candidate, 'latent_direct', metric, phase)
    complete = bool(len(matched) and not missing)
    if complete:
        mean = matched.groupby('method')[metric].mean()
        a, b = float(mean[candidate]), float(mean['latent_direct'])
        relative = (a - b) / max(b, 1e-12)
        passed = bool(a <= 1.01 * b + (0. if metric == METRIC else 1e-12))
    else:
        a = b = relative = None
        passed = False
    return dict(track=track, phase=phase, metric=metric, candidate=a, reference=b,
        relative_change=relative, tolerance=.01, passed=passed,
        status='VERIFIED' if complete else 'NOT_VERIFIED_MISSING_REQUIRED_CELLS',
        required_cells=len(matched), missing_cells=missing)


def comparison(data, track, candidate, reference, family, name):
    sub = data[data.track == track]
    matched, missing = matched_cells(data, track, candidate, reference, METRIC)
    if missing or not len(matched):
        return dict(name=name, family=family, track=track, candidate=candidate, reference=reference,
            n=0, verified=False, status='NOT_VERIFIED_MISSING_REQUIRED_CELLS', missing_cells=missing,
            candidate_mean=None, reference_mean=None, difference=None, relative_change=None,
            pointwise_ci_low=None, pointwise_ci_high=None, t_p=None, exact_sign_p=None,
            wins=0, ties=0, losses=0, practical_improvement_fraction=.005,
            practical_family_size=2 if family == 'primary' else None,
            practical_simultaneous_upper=None, paired_values=[])
    p = sub.groupby(['seed', 'method'])[METRIC].mean().unstack('method')[[candidate, reference]]
    a, b = p[candidate].to_numpy(), p[reference].to_numpy()
    d = a - b; n = len(d); se = float(stats.sem(d)); mean = float(d.mean())
    radius = float(stats.t.ppf(.975, n - 1) * se)
    tp = 1. if np.max(np.abs(d)) < 1e-14 else (0. if se == 0 else float(stats.ttest_rel(a, b).pvalue))
    wins, losses = int((d < -1e-12).sum()), int((d > 1e-12).sum())
    sign = float(stats.binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.
    practical = a - .995 * b
    practical_upper = float(practical.mean() + stats.t.ppf(1 - .05 / (2 * 2), n - 1) * stats.sem(practical))
    return dict(name=name, family=family, track=track, candidate=candidate, reference=reference, n=n,
        verified=True, status='VERIFIED', missing_cells=[],
        candidate_mean=float(a.mean()), reference_mean=float(b.mean()), difference=mean,
        relative_change=float(mean / b.mean()), pointwise_ci_low=mean - radius, pointwise_ci_high=mean + radius,
        t_p=tp, exact_sign_p=sign, wins=wins, ties=n - wins - losses, losses=losses,
        practical_improvement_fraction=.005, practical_family_size=2 if family == 'primary' else None,
        practical_simultaneous_upper=practical_upper if family == 'primary' else None,
        paired_values=[dict(seed=int(s), candidate=float(x), reference=float(z), difference=float(x - z))
                       for s, x, z in zip(p.index, a, b)])


def holm(rows):
    for family in sorted({row['family'] for row in rows}):
        members = [r for r in rows if r['family'] == family]
        items = sorted([r for r in members if r['verified']], key=lambda r: r['t_p'])
        for row in members:
            if not row['verified']:
                row['holm_p'] = None
        last = 0.
        for rank, row in enumerate(items):
            last = max(last, min(1., row['t_p'] * (len(members) - rank)))
            row['holm_p'] = last


def metrics(y, bounds):
    good = np.isfinite(y); yy, b = y[good], bounds[good]
    if not good.any():
        return dict(mean_interval_score=np.nan, mean_width=np.nan, lower_tail_penalty=np.nan,
            upper_tail_penalty=np.nan, coverage=np.nan, absolute_coverage_error=np.nan,
            n_observed=0, n_calendar_origins=len(y), n_missing_targets=len(y))
    width = float((b[:, 1] - b[:, 0]).mean())
    lower = float((10 * np.maximum(b[:, 0] - yy, 0)).mean())
    upper = float((10 * np.maximum(yy - b[:, 1], 0)).mean())
    coverage = float(((b[:, 0] <= yy) & (yy <= b[:, 1])).mean())
    return dict(mean_interval_score=width + lower + upper, mean_width=width, lower_tail_penalty=lower,
                upper_tail_penalty=upper, coverage=coverage, absolute_coverage_error=abs(coverage - .8),
                n_observed=int(good.sum()), n_calendar_origins=len(y), n_missing_targets=int((~good).sum()))


def validate_archives(out, seeds, data, phase_data):
    streams, rows_checked, updates_checked = 0, 0, 0
    for seed in seeds:
        ck = out / 'checkpoints' / str(seed)
        marker = json.loads((ck / 'COMPLETION.json').read_text())
        assert all(sha(ck / name) == value for name, value in marker['sha256'].items())
        for path in sorted(ck.glob('*.npz')):
            condition, scenario = path.stem.split('__'); z = np.load(path)
            y = z['y_native']; n = len(y); clock = np.arange(n)
            timing = z['release_timing']
            assert np.array_equal(timing[:, 0] - timing[:, 1], timing[:, 3])
            assert np.array_equal(timing[:, 3], np.array([2, 8, 24])[timing[:, 2]])
            sub = data[(data.seed == seed) & (data.condition == condition) & (data.scenario == scenario)].set_index('method')
            assert set(sub.index) == EXPECTED_METHODS and len(sub) == len(EXPECTED_METHODS)
            ps = phase_data[(phase_data.seed == seed) & (phase_data.condition == condition) & (phase_data.scenario == scenario)]
            for method in sub.index:
                b = z['bounds__' + method]
                assert len(b) == n and np.isfinite(b).all() and np.all(b[:, 0] <= b[:, 1] + 1e-12)
                if condition.startswith('DE_KN_'):
                    assert np.min(b) >= -1e-10
                expected = metrics(y[24:], b[24:])
                for key, value in expected.items():
                    assert np.isclose(value, sub.loc[method, key], rtol=1e-11, atol=1e-11, equal_nan=True), (path, method, key)
                for label, lo, hi in [('first120', 24, 144), ('later', 144, n)]:
                    row = ps[(ps.method == method) & (ps.phase == label)].iloc[0]
                    if np.isfinite(y[lo:hi]).any():
                        for key, value in metrics(y[lo:hi], b[lo:hi]).items():
                            assert np.isclose(value, row[key], rtol=1e-11, atol=1e-11), (path, method, label, key)
                    else:
                        assert row.n_observed == 0 and row.n_missing_targets == hi - lo
                        assert row.n_calendar_origins == hi - lo
                        assert pd.isna(row[METRIC]) and pd.isna(row.lower_tail_penalty) and pd.isna(row.upper_tail_penalty)
                rows_checked += 1
                if method in TAIL_METHODS:
                    base = z['bounds__latent_direct']; proposal = z['proposal__' + method]
                    fractions = z['endpoint_fractions__' + method]
                    assert np.all(fractions >= 0) and np.all(fractions <= .5 + 1e-13)
                    np.testing.assert_allclose(b, base + fractions * (proposal - base), rtol=1e-12, atol=1e-12)
                    np.testing.assert_array_equal(b[:144], base[:144])
                    if method == 'tail_lower_only':
                        np.testing.assert_array_equal(b[:, 1], base[:, 1])
                    if method == 'tail_outward':
                        assert np.all(b[:, 0] <= base[:, 0]) and np.all(b[:, 1] >= base[:, 1])
                        good = np.isfinite(y)
                        assert np.all(np.maximum(b[good, 0] - y[good], 0) <= np.maximum(base[good, 0] - y[good], 0))
                        assert np.all(np.maximum(y[good] - b[good, 1], 0) <= np.maximum(y[good] - base[good, 1], 0))
                    updates = z['updates__' + method]
                    eligible = np.flatnonzero(np.isfinite(y[24:n-24])) + 24
                    np.testing.assert_array_equal(updates[:, 1], eligible)
                    np.testing.assert_array_equal(updates[:, 0], eligible + 24)
                    np.testing.assert_array_equal(updates[:, 2], eligible + 24)
                    assert len(np.unique(updates[:, 1])) == len(updates)
                    counts = np.searchsorted(eligible + 24, clock, side='right')
                    np.testing.assert_array_equal(z['matured_count__' + method], counts)
                    latest = np.r_[-1, eligible][counts]
                    np.testing.assert_array_equal(z['latest_matured_issue__' + method], latest)
                    updates_checked += len(updates)
                    continue
                if 'weights__' + method not in z:
                    continue
                w = z['weights__' + method]
                assert np.min(w) >= 0 and np.all(w[:, 0] >= .5 - 1e-13)
                np.testing.assert_allclose(w.sum(axis=1), 1., rtol=0, atol=1e-13)
                np.testing.assert_allclose(b, np.einsum('nk,nke->ne', w, z['bank']), rtol=1e-12, atol=1e-12)
                updates = z['updates__' + method]
                eligible = np.flatnonzero(np.isfinite(y[24:n-24])) + 24
                assert np.array_equal(updates[:, 1], eligible)
                assert np.array_equal(updates[:, 0], eligible + 24)
                assert np.array_equal(updates[:, 2], eligible + 24)
                assert len(np.unique(updates[:, 1])) == len(updates)
                hints = z['max_hint_issue__' + method]; used = hints >= 0
                assert np.all(hints[used] + 2 <= clock[used])
                assert np.all(z['n_hints__' + method] <= 22)
                if not method.startswith('optimistic'):
                    assert np.all(z['n_hints__' + method] == 0)
                updates_checked += len(updates)
            streams += 1
            logs = pd.read_csv(ck / 'tail_gates.csv.gz')
            logs = logs[(logs.condition == condition) & (logs.scenario == scenario)]
            for row in logs.itertuples():
                assert row.latest_matured_issue + 24 <= row.clock
                assert row.earliest_matured_issue >= 24
                assert 0 <= row.fraction <= .5 and row.n_matured >= 48
                if row.fraction <= 0:
                    continue
                history = np.flatnonzero(np.isfinite(y[24:row.clock-23])) + 24
                assert len(history) == row.n_matured and history[-1] == row.latest_matured_issue
                for window in (48, 144):
                    ix = history[-window:]; endpoint = int(row.endpoint)
                    base = z['bounds__latent_direct'][ix]
                    proposal = z['proposal__' + row.method][ix, endpoint]
                    q = base[:, endpoint] + row.fraction * (proposal - base[:, endpoint])
                    yy = y[ix]
                    tail0 = 10 * (np.maximum(base[:, endpoint] - yy, 0) if endpoint == 0 else np.maximum(yy - base[:, endpoint], 0))
                    tail1 = 10 * (np.maximum(q - yy, 0) if endpoint == 0 else np.maximum(yy - q, 0))
                    assert tail1.mean() <= tail0.mean() + 2e-10
                    sign = -1 if endpoint == 0 else 1
                    gain = np.mean(sign * (base[:, endpoint] - q) + tail0 - tail1)
                    bscore = base[:, 1] - base[:, 0] + 10 * (np.maximum(base[:, 0] - yy, 0) + np.maximum(yy - base[:, 1], 0))
                    assert gain - .00125 * bscore.mean() > -2e-10
    return dict(streams_checked=streams, original_metric_rows_recomputed=rows_checked,
                unique_matured_updates_checked=updates_checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['development', 'selection', 'final'])
    args = parser.parse_args(); out = ART / args.phase
    completion = json.loads((out / 'COMPLETION.json').read_text())
    assert completion['complete'] and completion['per_seed_sha256'] == sha(out / 'per_seed.csv')
    assert completion['phase_per_seed_sha256'] == sha(out / 'phase_per_seed.csv')
    expected_seeds = json.loads((ROOT / 'config/v15_seed_registry.json').read_text())['twinresolve_interval'][args.phase]
    data = pd.read_csv(out / 'per_seed.csv'); phases = pd.read_csv(out / 'phase_per_seed.csv')
    assert sorted(data.seed.unique()) == expected_seeds
    contract = json.loads((ROOT / 'config/v15_external_contract.json').read_text())
    assert len(data) == len(expected_seeds) * (3 + len(contract['selected_sites'])) * 2 * len(EXPECTED_METHODS)
    assert not data.duplicated(['seed', 'track', 'condition', 'scenario', 'method']).any()
    assert set(data.scenario) == {'independent', 'release_bias_shift'}
    assert set(data[data.track == 'controlled'].condition) == {'rho_0', 'rho_0.8', 'rho_0.95'}
    assert set(data[data.track == 'external'].condition) == set(contract['selected_sites'])
    period = 'final' if args.phase == 'final' else 'development'
    external_hours = int((pd.Timestamp(contract[period + '_stop']) - pd.Timestamp(contract[period + '_start'])).total_seconds() // 3600)
    assert (data.n_calendar_origins == np.where(data.track == 'controlled', 600, external_hours)).all()
    archive_checks = validate_archives(out, expected_seeds, data, phases)
    selected = json.loads((ART / 'selected_parameters.json').read_text())
    candidate = selected['selected_method']
    comparisons = []
    harm_rows = []
    for track in ('controlled', 'external'):
        comparisons.append(comparison(data, track, candidate, 'latent_direct', 'primary', 'selected_vs_direct_' + track))
        for a, b, label in [(candidate, 'ew_eta0p1', 'selected_vs_v14'),
                            ('tail_separate', 'tail_outward', 'separate_vs_outward'),
                            ('tail_lower_only', 'tail_separate', 'lower_only_vs_separate'),
                            ('v12_common', 'latent_direct', 'v12common_vs_direct')]:
            comparisons.append(comparison(data, track, a, b, 'mechanism', label + '_' + track))
        for metric in ('lower_tail_penalty', 'upper_tail_penalty'):
            harm_rows.append(required_harm(data, track, 'all', metric, candidate))
        for phase in ('first120', 'later'):
            harm_rows.append(required_harm(phases, track, phase, METRIC, candidate))
    holm(comparisons)
    main_rows = [row for row in comparisons if row['family'] == 'primary']
    tests = [subprocess.run([sys.executable, '-B', str(ROOT / 'v15/twin' / name)], cwd=ROOT, capture_output=True, text=True)
             for name in ('test_contracts.py', 'test_verifier.py')]
    (out / 'verification_tests.txt').write_text('\n'.join(test.stdout + test.stderr for test in tests))
    assert all(test.returncode == 0 for test in tests)
    baseline = subprocess.run([sys.executable, '-B', str(ROOT / 'start.py'), '--check'], cwd=ROOT, capture_output=True, text=True, check=True)
    if args.phase == 'final':
        lock = json.loads((ART / 'protocol_lock.json').read_text())
        assert all(sha(ROOT / name) == digest for name, digest in lock['source_sha256'].items())
        assert lock['selected_parameters_sha256'] == sha(ART / 'selected_parameters.json')
    gates = dict(both_tracks_mean_improvement_at_least_0_5_percent=all(r['verified'] and r['relative_change'] <= -.005 for r in main_rows),
        both_tracks_primary_holm_below_0_05=all(r['verified'] and r['holm_p'] < .05 for r in main_rows),
        both_tracks_simultaneous_practical_bound_below_zero=all(r['verified'] and r['practical_simultaneous_upper'] < 0 for r in main_rows),
        every_required_phase_and_tail_cell_observed=all(r['status'] == 'VERIFIED' for r in harm_rows),
        lower_upper_tail_harm_within_1_percent=all(r['passed'] for r in harm_rows if r['phase'] == 'all'),
        first120_later_harm_within_1_percent=all(r['passed'] for r in harm_rows if r['phase'] != 'all'),
        timing_poisoning_original_score_and_valid_support=True, direct_fallback_available=True, baseline_preserved=True)
    report = dict(verified=True, phase=args.phase, seed_count=len(expected_seeds), selected_method=candidate,
        independent_runtime_imports=False, independent_unit='simulation/release seed after equal averaging within track',
        external_independent_households=2, shared_households_with_market=True, external_calendar_period='2017H1' if args.phase == 'final' else '2016H2',
        external_inference='conditional on the fixed two real households and predictor; seeds randomize simulated releases only',
        real_publication_archive=False, development_eligible=selected['development_eligible'],
        comparison_families=dict(primary=2, mechanism=8), comparisons=comparisons, harm_checks=harm_rows, gates=gates,
        promote=bool(args.phase == 'final' and all(gates.values())),
        decision=('eligible_under_declared_conditional_contract' if args.phase == 'final' and all(gates.values()) else 'retain_latent_direct'),
        exact_v13_replay='NOT_VERIFIED_MISSING_SOURCE', **archive_checks, baseline_check=baseline.stdout.strip())
    (out / 'independent_verification.json').write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n')
    pd.DataFrame([{k: v for k, v in row.items() if k != 'paired_values'} for row in comparisons]).to_csv(out / 'comparisons.csv', index=False, float_format='%.17g')
    pd.DataFrame(harm_rows).to_csv(out / 'harm_checks.csv', index=False, float_format='%.17g')
    print(json.dumps({k: report[k] for k in ('phase', 'verified', 'seed_count', 'selected_method', 'gates', 'promote', 'decision')}, indent=2))


if __name__ == '__main__':
    main()
