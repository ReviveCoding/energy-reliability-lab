"""Recompute all primary statistics from raw rows without project runtimes."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import t, binomtest

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'v12'
NAMES = json.loads((HERE / 'PROJECT_NAMES.json').read_text())['names']


def read(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[''])


def pairs(folder, row, raw, cfg):
    if folder == 'deviceguard':
        c = cfg['v12']
        g = raw[(raw.response_type == c['primary_response']) & (raw.budget_per_case == c['primary_budget']) & (raw.price == c['primary_price'])]
        if row.scope != '5conditions':
            g = g[g.condition == row.scope]
        p = g.groupby(['seed', 'policy'])[c['primary_metric']].mean().unstack()
    elif folder == 'market':
        p = raw.groupby(['seed', 'method']).primary_loss.mean().unstack()
    elif folder == 'signal':
        p = raw[raw.label_delay == row.delay].groupby(['seed', 'method']).objective.mean().unstack()
    elif folder == 'physical':
        spec = next(x for x in cfg['primary_comparisons'] if x['id'] == row.id)
        p = raw[raw.noise_mode.isin(spec['noise_modes'])].groupby(['seed', 'method']).response_mae_kwh.mean().unstack()
    else:
        p = raw[raw.track == row.scope].groupby(['seed', 'method']).mean_interval_score.mean().unstack()
    p = p.sort_index()
    assert len(p) == 16 and not p[[row.candidate, row.reference]].isna().any().any()
    return p[row.candidate].to_numpy(float), p[row.reference].to_numpy(float)


def expected_statistics(x, y):
    difference = x - y
    n = len(x)
    sd = difference.std(ddof=1)
    sem = sd / np.sqrt(n)
    mean = difference.mean()
    half = t.ppf(.975, n - 1) * sem
    p_t = float(2 * t.sf(abs(mean / sem), n - 1)) if sd > 1e-14 else (1. if abs(mean) < 1e-12 else 0.)
    wins = int((difference < -1e-12).sum())
    losses = int((difference > 1e-12).sum())
    return dict(candidate_mean=x.mean(), reference_mean=y.mean(), difference=mean,
        relative_change_percent=100 * mean / y.mean(), ci95_low=mean - half, ci95_high=mean + half,
        p_t=p_t, p_sign=binomtest(wins, wins + losses).pvalue if wins + losses else 1.,
        wins=wins, losses=losses, ties=n - wins - losses, n_pairs=n)


def adjusted(values):
    order = np.argsort(values, kind='stable')
    answer = np.empty(len(values))
    running = 0.
    for rank, idx in enumerate(order):
        running = max(running, (len(order) - rank) * values[idx])
        answer[idx] = min(1., running)
    return answer


def main():
    frames, checks = [], {}
    for folder, project in NAMES.items():
        source = HERE / folder / 'results/primary_comparisons.csv'
        p = read(source)
        raw_file = 'policy_rows.csv' if folder == 'signal' else 'per_seed.csv'
        raw = read(HERE / folder / 'results' / raw_file)
        cfg = json.loads((HERE / folder / 'protocol.json').read_text())
        if 'project' in p:
            p['source_project_name'] = p['project']
        p['project'] = project
        rename = {'diff': 'difference', 'relative_percent': 'relative_change_percent', 'ci_low': 'ci95_low', 'ci_high': 'ci95_high'}
        p = p.rename(columns={k: v for k, v in rename.items() if k in p and v not in p})
        if 'p_t_holm' not in p:
            p['p_t_holm'] = p['p_holm']
        if 'scope' not in p:
            p['scope'] = p['family']
        if 'metric' not in p:
            p['metric'] = 'native_MAE_kW' if folder == 'market' else 'native_interval_score_alpha0.2'
        if 'contrast_id' not in p:
            p['contrast_id'] = p['id'] if 'id' in p else p.candidate + '_vs_' + p.reference + '__' + p.scope
        if folder == 'signal':
            p['contrast_id'] += '__delay' + p.delay.astype(str)
            p['practical_confirmed'] = p.practical_mean_improvement
            p['analysis_role'] = np.where(p['primary'], 'primary', 'preregistered_stress')
            rule = 'Mean absolute J improvement>=.01 plus Holm t; not a confidence guarantee of improvement>=.01.'
        elif folder == 'deviceguard':
            p['practical_confirmed'] = np.where(p.family.eq('deployment_macro'), p.relative_change_percent <= -.5, np.nan)
            rule = 'Promotion: mean .5% gain vs sensitivity and v10, Holm t, stable1% and shifted no-query .5% harm gates; no CI equivalence claim.'
        elif folder == 'physical':
            rule = '1% relative improvement: one-sided family-Bonferroni95 upper<0 plus Holm t; fixed-menu certificate is a separate guarantee.'
        else:
            rule = '.5% relative improvement: two-sided family-Bonferroni95 upper<0 plus Holm t and declared additional deployment gates.'
        p['practical_rule'] = rule
        if 'analysis_role' not in p:
            p['analysis_role'] = 'primary'
        numeric_errors, computed = [], []
        for _, row in p.iterrows():
            x, y = pairs(folder, row, raw, cfg)
            expected = expected_statistics(x, y)
            for field, value in expected.items():
                error = abs(float(row[field]) - float(value))
                numeric_errors.append(error)
                np.testing.assert_allclose(row[field], value, rtol=1e-9, atol=1e-11, err_msg=f'{project}:{row.contrast_id}:{field}')
            if folder in ('market', 'physical', 'twinresolve'):
                size = int((p.family == row.family).sum())
                fraction = .01 if folder == 'physical' else .005
                margin = x - (1 - fraction) * y
                q = 1 - .05 / size if folder == 'physical' else 1 - .05 / (2 * size)
                upper = margin.mean() + t.ppf(q, 15) * margin.std(ddof=1) / 4
                np.testing.assert_allclose(upper, row.practical_simultaneous95_high, rtol=1e-9, atol=1e-11)
                assert bool(row.practical_confirmed) == bool(upper < 0)
            if folder == 'signal':
                assert bool(row.practical_mean_improvement) == bool((x - y).mean() <= -.01)
            computed.append(expected)
        expected_frame = pd.DataFrame(computed)
        for _, ids in p.groupby('family').groups.items():
            for field in ('p_t', 'p_sign'):
                actual = p.loc[ids, field + '_holm'].to_numpy(float)
                expected = adjusted(expected_frame.loc[ids, field].to_numpy(float))
                np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-11)
        p['source_family'] = p['family']
        p['family'] = [family if family.startswith(project + ':') else project + ':' + family for family in p.family]
        p['source_file'] = str(source.relative_to(ROOT))
        frames.append(p)
        checks[project] = dict(passed=True, raw_rows=len(raw), prespecified_comparisons=len(p),
            analysis_roles=p.analysis_role.value_counts().to_dict(), seed_pairs_each=16,
            maximum_statistic_absolute_error=max(numeric_errors), family_sizes=p.groupby('family').size().to_dict(),
            inference_recomputed_without_project_runtime=True)
    combined = pd.concat(frames, ignore_index=True)
    assert len(combined) == 46 and set(combined.n_pairs) == {16}
    assert combined.analysis_role.value_counts().to_dict() == {'primary': 36, 'preregistered_stress': 10}
    first = ['project', 'contrast_id', 'analysis_role', 'scope', 'family', 'candidate', 'reference', 'metric', 'n_pairs',
        'candidate_mean', 'reference_mean', 'difference', 'relative_change_percent', 'ci95_low', 'ci95_high',
        'p_t', 'p_sign', 'p_t_holm', 'p_sign_holm', 'wins', 'ties', 'losses', 'practical_rule',
        'practical_confirmed', 'source_file']
    combined[first + [c for c in combined if c not in first]].to_csv(HERE / 'PRIMARY_COMPARISONS.csv', index=False)
    result = dict(passed=True, prespecified_comparisons=46,
        source_defined_primary_comparisons=36, signal_preregistered_stress_comparisons=10, projects=checks,
        separate_family_correction=True, pooled_global_success_claim=False,
        selection_and_replay_are_not_extra_statistical_units=True)
    (HERE / 'integration/INDEPENDENT_STATISTICS.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
