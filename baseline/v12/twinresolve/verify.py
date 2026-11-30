"""Independent saved-prediction, pairing, information-clock and replay audit."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import sys
sys.dont_write_bytecode = True
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_saved_predictions(directory, cfg):
    d = pd.read_csv(directory / 'per_seed.csv', keep_default_na=False)
    keys = ['seed', 'track', 'condition', 'scenario', 'method']
    assert not d.duplicated(keys).any()
    maxima = {}
    comparisons = 0
    native_targets = 0
    for (seed, condition, scenario), group in d.groupby(['seed', 'condition', 'scenario']):
        fn = directory / 'checkpoints' / f'seed{seed}' / f'{condition}__{scenario}.npz'
        with np.load(fn, allow_pickle=False) as archive:
            warm = cfg['warmup_origins']
            y = archive['y'][warm:]
            scale = float(archive['scale'])
            centers = archive['centers'][warm:]
            valid = np.isfinite(y)
            yy = y[valid]
            native_targets += int(valid.sum())
            for _, row in group.iterrows():
                q = archive[row.method][warm:]
                assert np.isfinite(q).all() and (q[:, 1] >= q[:, 0]).all()
                if archive['physical_support']:
                    assert np.min(q * scale + centers[:, None]) >= -1e-10
                qq = q[valid]
                width = (qq[:, 1] - qq[:, 0]) * scale
                lower = 2 / cfg['alpha'] * np.maximum(qq[:, 0] - yy, 0) * scale
                upper = 2 / cfg['alpha'] * np.maximum(yy - qq[:, 1], 0) * scale
                coverage = ((yy >= qq[:, 0]) & (yy <= qq[:, 1])).mean()
                recomputed = {
                    'mean_interval_score': (width + lower + upper).mean(),
                    'mean_width': width.mean(), 'lower_tail_penalty': lower.mean(),
                    'upper_tail_penalty': upper.mean(), 'coverage': coverage,
                    'lower_miss_rate': (yy < qq[:, 0]).mean(),
                    'upper_miss_rate': (yy > qq[:, 1]).mean(),
                    'n_test': valid.sum(), 'n_missing_targets': (~valid).sum(),
                }
                if row.method.startswith('guard_'):
                    w = archive['weight_' + row.method]
                    assert set(np.unique(w)).issubset(set(cfg['gate_strengths']))
                    first_correction = warm + cfg['exclude_initial_scored'] + cfg['calibration_minimum'] - 1 + cfg['release_lags'][-1]
                    first_gate = first_correction + cfg['gate_minimum'] - 1 + cfg['release_lags'][-1]
                    assert np.all(w[:first_gate] == 0)
                    source = 'settled_conditional' if 'conditional' in row.method else 'settled_global'
                    expected = archive['latent_direct'] + w[:, None] * (archive[source] - archive['latent_direct'])
                    np.testing.assert_allclose(archive[row.method], expected, rtol=1e-11, atol=1e-11)
                    recomputed.update(active_fraction=(w[warm:] > 0).mean(), mean_strength=w[warm:].mean())
                for key, value in recomputed.items():
                    error = abs(float(row[key]) - float(value))
                    maxima[key] = max(maxima.get(key, 0.), error)
                    np.testing.assert_allclose(float(row[key]), value, rtol=1e-10, atol=1e-10)
                comparisons += 1
    return {'rows_recomputed': comparisons, 'target_observations_in_cases': native_targets,
            'max_absolute_errors': maxima}


def audit_statistics(directory, cfg, selected):
    d = pd.read_csv(directory / 'per_seed.csv', keep_default_na=False)
    p = pd.read_csv(directory / 'primary_comparisons.csv', keep_default_na=False)
    assert len(p) == 10 and (p.n_pairs == 16).all()
    records = []
    maximum = 0.
    for _, row in p.iterrows():
        g = d[d.track == row.scope]
        pivot = g.pivot_table(index='seed', columns='method', values='mean_interval_score', aggfunc='mean')
        assert set(pivot.index) == set(cfg['final_seeds'])
        x, y = pivot[row.candidate].to_numpy(), pivot[row.reference].to_numpy()
        diff = x - y
        n = len(diff)
        sd = diff.std(ddof=1)
        sem = sd / np.sqrt(n)
        ordinary_half = student_t.ppf(.975, n - 1) * sem
        practical = x - (1 - cfg['practical_fraction']) * y
        practical_half = student_t.ppf(1 - .05 / (2 * 5), n - 1) * practical.std(ddof=1) / np.sqrt(n)
        p_t = float(2 * student_t.sf(abs(diff.mean() / sem), n - 1)) if sd > 1e-14 else (1. if abs(diff.mean()) < 1e-12 else 0.)
        wins, losses = int((diff < -1e-12).sum()), int((diff > 1e-12).sum())
        p_sign = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
        expected = dict(candidate_mean=x.mean(), reference_mean=y.mean(), difference=diff.mean(),
            relative_change_percent=100 * diff.mean() / y.mean(), ci95_low=diff.mean() - ordinary_half,
            ci95_high=diff.mean() + ordinary_half, p_t=p_t, p_sign=p_sign,
            practical_contrast_mean=practical.mean(), practical_simultaneous95_low=practical.mean() - practical_half,
            practical_simultaneous95_high=practical.mean() + practical_half,
            wins=wins, losses=losses, ties=n - wins - losses)
        for key, value in expected.items():
            maximum = max(maximum, abs(float(row[key]) - float(value)))
            np.testing.assert_allclose(float(row[key]), value, rtol=1e-10, atol=1e-10)
        assert bool(row.practical_confirmed) == bool(practical.mean() + practical_half < 0)
        records.append({'family': row.family, 'p_t': p_t, 'p_sign': p_sign})
    calc = pd.DataFrame(records)
    for key in ('p_t', 'p_sign'):
        for _, group in calc.groupby('family'):
            ordered = group.sort_values(key, kind='stable')
            adjusted, largest = {}, 0.
            for rank, (idx, row) in enumerate(ordered.iterrows()):
                largest = max(largest, min(1., (len(ordered) - rank) * row[key]))
                adjusted[idx] = largest
            for idx, expected in adjusted.items():
                np.testing.assert_allclose(p.loc[idx, key + '_holm'], expected, atol=1e-12, rtol=1e-10)
    decision = json.loads((directory / 'decision.json').read_text())
    main = p[(p.declared_candidate == 'selected') & (p.declared_reference == 'latent_direct')]
    passed = bool((main.practical_confirmed & (main.p_t_holm < .05)).all())
    assert decision['promote_all_tracks'] == passed
    assert decision['retained_default'] == (selected['selected_method'] if passed else 'latent_direct')
    return {'primary_rows': len(p), 'seed_pairs_each': 16, 'family_sizes': [5, 5],
            'maximum_statistic_error': maximum, 'decision_recomputed': True}


def audit_clocks(directory, cfg):
    o = pd.read_csv(directory / 'optimizer.csv', keep_default_na=False)
    g = pd.read_csv(directory / 'gate_decisions.csv', keep_default_na=False)
    delay = cfg['release_lags'][-1]
    assert (o.latest_matured_issue + delay <= o.clock).all()
    assert (o.earliest_matured_issue >= cfg['warmup_origins']).all()
    assert (o.n_matured <= cfg['calibration_window']).all()
    assert (o.objective <= o.zero_objective + 1e-10).all()
    settled = o[o.method.str.startswith('settled_')]
    assert (settled.earliest_matured_issue >= cfg['warmup_origins'] + cfg['exclude_initial_scored']).all()
    mature = g[g.latest_matured_issue >= 0]
    assert (mature.latest_matured_issue + delay <= mature.clock).all()
    start = cfg['warmup_origins'] + cfg['exclude_initial_scored'] + cfg['calibration_minimum'] - 1 + delay
    assert (mature.earliest_matured_issue >= start).all()
    assert (g[g.n_matured < cfg['gate_minimum']].strength == 0).all()
    assert set(g.strength).issubset(set(cfg['gate_strengths']))
    return {'optimizer_rows': len(o), 'optimizer_failures': int((~o.success.astype(bool)).sum()),
            'gate_log_rows': len(g), 'first_settled_fit': int(settled.clock.min()),
            'first_gate_eligible_clock': start + cfg['gate_minimum'] - 1 + delay,
            'matured_outcomes_only': True, 'fitted_objective_not_worse_than_zero': True}


def audit_replay(cfg):
    seed = cfg['final_seeds'][0]
    a = HERE / 'results/checkpoints' / f'seed{seed}'
    b = HERE / 'reproduce/checkpoints' / f'seed{seed}'
    assert b.is_dir()
    max_error = 0.
    arrays = 0
    for p in sorted(a.glob('*.npz')):
        with np.load(p, allow_pickle=False) as x, np.load(b / p.name, allow_pickle=False) as y:
            assert set(x.files) == set(y.files)
            for key in x.files:
                xx, yy = x[key], y[key]
                np.testing.assert_array_equal(np.isnan(xx), np.isnan(yy))
                np.testing.assert_allclose(xx, yy, equal_nan=True, rtol=1e-11, atol=1e-11)
                if xx.dtype.kind != 'b':
                    max_error = max(max_error, float(np.nanmax(np.abs(xx - yy))))
                arrays += 1
    for fn in ('per_seed.csv', 'phase_per_seed.csv', 'optimizer.csv', 'gate_decisions.csv'):
        x, y = (pd.read_csv(folder / fn, keep_default_na=False) for folder in (a, b))
        pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-11, atol=1e-11)
    return {'first_final_seed': seed, 'arrays_compared': arrays, 'maximum_absolute_array_error': max_error,
            'metrics_optimizer_and_gate_logs_reproduced': True}


def main():
    cfg = json.loads((HERE / 'protocol.json').read_text())
    selected = json.loads((HERE / 'selected_parameters.json').read_text())
    lock = json.loads((HERE / 'protocol_lock.json').read_text())
    for rel, expected in lock.items():
        assert digest(ROOT / rel) == expected, rel
    assert selected['development_results_sha256'] == digest(HERE / 'development/per_seed.csv')
    assert set(cfg['development_seeds']).isdisjoint(cfg['final_seeds'])
    assert json.loads((HERE / 'CONTRACT_VERIFICATION.json').read_text())['passed']
    result = dict(passed=True, source_lock_verified=len(lock), development_final_seeds_disjoint=True,
        raw=audit_saved_predictions(HERE / 'results', cfg),
        statistics=audit_statistics(HERE / 'results', cfg, selected),
        clocks=audit_clocks(HERE / 'results', cfg), replay=audit_replay(cfg),
        limitations=['fixed external targets reused', 'seed uncertainty is not household uncertainty',
                     'no formal coverage, risk, noninferiority or regret guarantee'])
    (HERE / 'VERIFICATION.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
