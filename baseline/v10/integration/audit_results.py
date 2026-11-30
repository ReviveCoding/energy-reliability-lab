"""Independent arithmetic audit of the five frozen v10 result tables.

This script does not import project analysis functions, select methods, fit
models, or alter locked experiment files. It reaggregates raw numerical rows.
The optional parent check is for the full original workspace, not the reduced
reproduction bundle whose prior dependencies are intentionally a subset.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import argparse, hashlib, json, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
V10 = HERE.parent
LAB = V10.parent
NAMES = dict(deviceguard='DeviceGuard', market='MarketForge', signal='SignalForge',
             physical='PhysicalTwin', twinresolve='TwinResolve')
ALIASES = {
    'relative_change_percent': ['relative_change_percent', 'relative_percent'],
    'ci95_low': ['ci95_low', 'ci95_pointwise_low'],
    'ci95_high': ['ci95_high', 'ci95_pointwise_high'],
    'p_t': ['p_t', 'p_unadjusted'], 'p_sign': ['p_sign', 'sign_p'],
    'p_t_holm': ['p_t_holm', 'p_holm'],
    'p_sign_holm': ['p_sign_holm', 'sign_p_holm'],
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        allow_nan=False) + '\n')


def read(path):
    return pd.read_csv(path, keep_default_na=False)


def holm(p):
    p = np.asarray(p, float)
    ix = np.argsort(p, kind='stable')
    result = np.empty(len(p))
    result[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * np.arange(len(p), 0, -1)))
    return result


def paired(a, b):
    assert a.index.equals(b.index), 'Pairing must use seed identity'
    av, bv = np.asarray(a, float), np.asarray(b, float)
    d = av - bv
    n = len(d)
    assert n == 16 and np.isfinite(d).all()
    sd = float(d.std(ddof=1)); se = sd / np.sqrt(n)
    mean = float(d.mean())
    p = float(stats.ttest_rel(av, bv).pvalue) if sd > 1e-15 else (1. if abs(mean) < 1e-12 else 0.)
    half = float(stats.t.ppf(.975, n-1) * se)
    wins, losses = int((d < -1e-12).sum()), int((d > 1e-12).sum())
    sign = float(stats.binomtest(wins, wins + losses).pvalue) if wins + losses else 1.
    return dict(n_pairs=n, candidate_mean=float(av.mean()), reference_mean=float(bv.mean()),
        difference=mean, relative_change_percent=100 * mean / float(bv.mean()),
        ci95_low=mean-half, ci95_high=mean+half, p_t=p, p_sign=sign,
        wins=wins, losses=losses, ties=n-wins-losses)


def canonical(row):
    result = dict(row)
    for dest, names in ALIASES.items():
        for name in names:
            if name in row:
                result[dest] = row[name]
                break
    return result


def vectors(project, raw, r):
    metric = ''
    if project == 'deviceguard':
        if r.get('comparison_role') == 'promotion_macro':
            g = raw[raw.response_type.eq('heterogeneous') & raw.budget_per_case.eq(.5)
                    & raw.price.eq(.02) & raw.condition.ne('after_current_audit_shift')]
        else:
            g = raw.copy()
            for k in ['condition', 'response_type', 'budget_per_case', 'price']:
                g = g[g[k].eq(r[k])]
        method = 'policy'; metric = 'total_objective_mse_plus_price'
    elif project == 'market':
        g = raw[raw.dataset.eq(r['dataset'])]; method = 'method'; metric = 'primary_loss'
    elif project == 'signal':
        g = raw[raw.cap.eq(int(r['cap'])) & raw.label_delay.eq(int(r['delay']))]
        method = 'method'; metric = 'objective'
    elif project == 'physical':
        g = raw[raw.noise_mode.isin(['gaussian_nominal', 'gaussian_scale150'])]
        method = 'method'; metric = 'response_mae_kwh'
    else:
        g = raw[raw.track.eq(r['scope'])]; method = 'method'; metric = 'mean_interval_score'
    grouped = g.groupby(['seed', method])[metric].mean().unstack()
    a, b = grouped[r['candidate']].sort_index(), grouped[r['reference']].sort_index()
    return a, b, metric


def check_accounting(project, raw):
    checks = []
    if project == 'deviceguard':
        expected = raw.actual_deployment_cost + raw.upfront_total_cost
        assert np.allclose(expected, raw.total_actual_cost, atol=1e-10, rtol=1e-12)
        expected_j = raw.mse_mean + raw.price * raw.total_actual_cost / raw.decision_cases
        assert np.allclose(expected_j, raw.total_objective_mse_plus_price, atol=1e-12)
        assert (raw.total_actual_cost <= np.floor(raw.budget_per_case * raw.decision_cases) + 1e-10).all()
        checks += ['deployment_plus_audit_cost', 'objective_from_raw_cost', 'budget_cap']
    elif project == 'signal':
        cfg = json.loads((V10/project/'protocol.json').read_text())
        price = cfg['price']
        # Protocol declares 0.1; allow no silently inferred heterogeneous price.
        assert float(price) == .1
        H = cfg['horizon']
        elapsed = np.minimum(raw.service_elapsed, H)
        episode = (elapsed * raw.baseline_risk + (H-elapsed) * raw.expected_log_loss) / H
        assert np.allclose(episode, raw.episode_average_log_loss, atol=1e-12)
        objective = episode + .1 * raw.current_label_requests / H
        assert np.allclose(objective, raw.objective, atol=1e-12)
        checks += ['independent_episode_wait_cost', 'label_cost_including_abstention']
    elif project == 'physical':
        assert np.array_equal(raw.n_physical_rollouts, 2 * raw.n_observed_pairs)
        assert raw.anchor_max_change_kwh.max() == 0
        assert raw.constraint_min_slack.min() >= -1e-8
        # These untouched controls are exactly identical across audit stresses.
        controls = raw[raw.method.isin(['frozen_base', 'target36_unchecked', 'target72_unchecked'])]
        assert (controls.groupby(['seed', 'mechanism', 'cell', 'method']).response_mae_kwh.nunique() == 1).all()
        checks += ['pair_rollout_conversion', 'anchors_preserved', 'constraints_preserved', 'unchanged_controls_across_noise_modes']
    return checks


def audit_project(project):
    root = V10/project/'results'
    filename = 'rows.csv' if project == 'market' else 'policy_rows.csv' if project == 'signal' else 'per_seed.csv'
    raw = read(root/filename)
    frame = read(root/'primary_comparisons.csv')
    source_rows = frame.to_dict('records')
    if project == 'deviceguard':
        extra = read(root/'macro_comparison.csv').to_dict('records')
        for r in extra:
            r.update(reference='sensitivity_optional', comparison_role='promotion_macro',
                     condition='original_four_macro', response_type='heterogeneous', budget_per_case=.5, price=.02)
        source_rows += extra
    records = []
    max_error = 0.
    for r0 in source_rows:
        r = canonical(r0)
        a, b, metric = vectors(project, raw, r)
        actual = paired(a, b)
        for key, value in actual.items():
            error = abs(float(value) - float(r[key]))
            max_error = max(max_error, error)
            assert np.isclose(value, float(r[key]), atol=5e-10, rtol=1e-8), (project, key, value, r[key])
        if project == 'twinresolve':
            fraction = float(r['practical_fraction'])
            margin = np.asarray(a - (1-fraction) * b)
            half = float(stats.t.ppf(1-.05/8, len(margin)-1) * stats.sem(margin))
            lo, hi = float(margin.mean()-half), float(margin.mean()+half)
            assert np.isclose(lo, r['practical_simultaneous95_low'], atol=5e-10)
            assert np.isclose(hi, r['practical_simultaneous95_high'], atol=5e-10)
            assert bool(hi < 0) == bool(r['practical_confirmed'])
        record = dict(r)
        record.update(project=NAMES[project], metric=metric,
            comparison_role=r.get('comparison_role', 'primary'), lower_is_better=True,
            source_file=str((root/'primary_comparisons.csv').relative_to(LAB)),
            independent_unit='simulation_seed', arithmetic_recomputed=True)
        if project == 'physical':
            record.update(scope='homoscedastic_Gaussian_sigma0.04_and0.06_macro', unit='kWh',
                          practical_fraction=.01, practical_mean_improvement=actual['relative_change_percent'] <= -1.)
        elif project == 'signal':
            record.update(scope='estimated_p0_256_cap512_delay0', unit='expected_log_loss_plus_incremental_cost')
        elif project == 'deviceguard':
            record.update(scope=r['condition'], unit='synthetic_MSE_plus_price_per_case')
        elif project == 'market':
            record.update(scope='UCI235_rolling2009_2010_macro', unit='kW',
                          independent_unit='algorithm_and_acquisition_simulation_seed')
        else:
            record.update(unit='kW' if r['scope']=='external' else 'standardized_simulation_interval_score')
            if r['scope']=='external': record['independent_unit']='release_simulation_seed'
        if project == 'deviceguard' and r.get('comparison_role') == 'promotion_macro':
            record['source_file'] = str((root/'macro_comparison.csv').relative_to(LAB))
        if project == 'market' or (project == 'twinresolve' and r['scope'] == 'external'):
            record['inference_scope'] = 'conditional_on_fixed_single_household_targets; not independent_households_or_years'
        else:
            record['inference_scope'] = 'controlled_simulation_laws'
        records.append(record)
    unified = pd.DataFrame(records)
    for _, ids in unified.groupby('family').groups.items():
        for src, dest in [('p_t', 'p_t_holm'), ('p_sign', 'p_sign_holm')]:
            expect = holm(unified.loc[ids, src])
            assert np.allclose(expect, unified.loc[ids, dest].astype(float), atol=5e-10, rtol=1e-8)
    result = dict(project=NAMES[project], raw_rows=len(raw), primary_and_promotion_rows=len(records),
        unique_seeds=int(raw.seed.nunique()), arithmetic_passed=True,
        max_absolute_statistic_roundtrip_error=max_error, holm_families=unified.family.value_counts().to_dict(),
        accounting_checks=check_accounting(project, raw),
        raw_sha256=sha(root/filename), primary_sha256=sha(root/'primary_comparisons.csv'))
    return records, result


def parents():
    snapshot = json.loads((V10/'PARENT_SHA256.json').read_text())
    bad, missing = [], []
    for name, value in snapshot['files'].items():
        p = LAB/name
        if not p.is_file(): missing.append(name)
        elif sha(p) != value: bad.append(name)
    result = dict(original_workspace_only=True, checked=len(snapshot['files']),
                  unchanged=not bad and not missing, changed_files=bad, missing_files=missing)
    assert result['unchanged'], result
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--projects', nargs='+', choices=list(NAMES), default=list(NAMES))
    parser.add_argument('--parents', action='store_true')
    args = parser.parse_args()
    combined, checks = [], []
    for project in args.projects:
        records, record = audit_project(project)
        combined.extend(records); checks.append(record)
    pd.DataFrame(combined).to_csv(HERE/'primary_comparisons_recomputed.csv', index=False, float_format='%.17g')
    output = dict(completed_utc=datetime.now(timezone.utc).isoformat(), passed=True,
                  projects=checks, python=platform.python_version(),
                  independent_from_project_aggregation_implementations=True,
                  no_model_fitting_or_parameter_selection=True)
    if args.parents: output['parent_preservation'] = parents()
    dump(HERE/'ARITHMETIC_AUDIT.json', output)
    print(json.dumps(output, ensure_ascii=False, default=lambda x: x.item() if isinstance(x, np.generic) else str(x)))


if __name__ == '__main__': main()
