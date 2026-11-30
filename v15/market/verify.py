"""Independent reconstruction from saved outputs; no experiment imports."""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ART = ROOT/'artifacts/v15/market'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def holm(values):
    p = np.asarray(values, float)
    order = np.argsort(p, kind='stable')
    out = np.empty(len(p))
    out[order] = np.minimum(1., np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out


def contrast(candidate, reference):
    a, b = np.asarray(candidate, float), np.asarray(reference, float)
    d = a-b
    n = len(d)
    if a.shape != b.shape or n < 2 or not np.isfinite(d).all():
        raise ValueError('invalid paired sample')
    mean = float(d.mean())
    se = float(d.std(ddof=1)/np.sqrt(n))
    critical = float(stats.t.ppf(.975, n-1))
    p = 1. if se == 0. and mean == 0. else (0. if se == 0. else float(2*stats.t.sf(abs(mean/se), n-1)))
    wins, ties, losses = int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())
    return dict(n=n, candidate_mean=float(a.mean()), reference_mean=float(b.mean()),
                mean_difference=mean, standard_error=se, df=n-1,
                ci95_low=mean-critical*se, ci95_high=mean+critical*se, paired_t_p=p,
                exact_sign_p=float(stats.binomtest(wins, wins+losses, .5).pvalue) if wins+losses else 1.,
                wins=wins, ties=ties, losses=losses,
                improvement_fraction=float(1-a.mean()/b.mean()))


def baseline_preserved():
    frozen = json.loads((ROOT/'config/frozen_files.json').read_text())
    failed = [name for name, item in frozen.items() if sha(ROOT/name) != item['sha256']]
    if failed:
        raise AssertionError('immutable baseline mismatch: '+str(failed))
    prior = json.loads((ROOT/'config/v15_prior_evidence_snapshot.json').read_text())['files']
    present, absent = 0, 0
    for name, item in prior.items():
        path = ROOT/name
        if path.exists():
            present += 1
            if sha(path) != item['sha256']:
                raise AssertionError('prior source/evidence changed: '+name)
        else:
            absent += 1
    return dict(frozen_baseline_files=len(frozen), prior_local_files_checked=present,
                prior_raw_files_not_present_in_worktree=absent,
                full_original_prior_artifact_audit_owner='integration')


def verify_case(case, phase, selected, execution_hashes):
    receipt = json.loads((case/'case_complete.json').read_text())
    if receipt['source_hashes'] != execution_hashes:
        raise AssertionError('case source disagrees with phase execution')
    for name, digest in receipt['artifact_sha256'].items():
        if sha(case/name) != digest:
            raise AssertionError('case artifact hash mismatch: '+str(case/name))
    z = np.load(case/'predictions.npz', allow_pickle=False)
    rows, states = pd.read_csv(case/'per_seed.csv'), pd.read_csv(case/'state_per_seed.csv')
    expected_methods = {'legacy_full', 'legacy_early', 'v11_input', 'v11_endpoint',
        'residual_endpoint', 'direct_endpoint', 'residual_global', 'residual_recent_guard',
        'v14_selected', 'time_direct_h24', 'time_direct_h168', 'origin_direct', 'time_residual_h168'}
    if phase == 'final':
        expected_methods.add('selected_policy')
    if set(rows.method) != expected_methods:
        raise AssertionError('a registered comparator is absent or an unregistered method was added')
    target, state, wp = z['target'], z['state'], z['weights'][:, None]
    if not np.isfinite(target).all() or (target < 0).any() or not (np.diff(z['origins']) > 0).all():
        raise AssertionError('invalid observed targets or compressed clock')
    for row in rows.itertuples():
        pred = z[row.method]
        if not np.isfinite(pred).all() or (pred < 0).any():
            raise AssertionError('invalid forecast')
        loss = np.abs(pred-target)
        np.testing.assert_allclose(float((wp*loss).sum()/len(target)), row.primary_loss, rtol=1e-12, atol=1e-12)
        for state_id in range(3):
            mask = state == state_id
            mass = float((wp*mask).sum())
            sub = states[(states.method == row.method) & (states.state == state_id)]
            if len(sub) != 1:
                raise AssertionError('state row multiplicity')
            np.testing.assert_allclose(float((wp*mask*loss).sum()/mass), sub.iloc[0].conditional_loss, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(mass, sub.iloc[0].weighted_origin_mass, rtol=1e-12, atol=1e-12)
    if phase == 'final':
        np.testing.assert_array_equal(z['selected_policy'], z[selected])
    trace = np.load(case/'issued_experts.npz', allow_pickle=False)
    variants = ['time_direct_h24', 'time_direct_h168', 'origin_direct', 'time_residual_h168']
    for name in variants:
        weights, experts = trace[name+'__weights'], trace[name+'__issued_experts']
        if weights.shape != (4, len(target), 5) or experts.shape != weights.shape:
            raise AssertionError('issued expert shape')
        np.testing.assert_allclose(weights.sum(axis=-1), 1., atol=1e-12)
        if (weights < 0).any() or weights[:, :, 0].min() < .2-1e-12:
            raise AssertionError('convexity or legacy anchor failed')
        np.testing.assert_allclose(np.sum(weights*experts, axis=-1), z[name], rtol=1e-12, atol=1e-12)
        for idx, expert_name in enumerate(['legacy_full', 'v11_input', 'residual_endpoint', 'direct_endpoint']):
            valid = trace[name+'__expert_valid'][:, :, idx]
            np.testing.assert_array_equal(experts[:, :, idx][valid], z[expert_name][valid])
        if name == 'time_residual_h168' and np.any(weights[:, :, 3] != 0.):
            raise AssertionError('inactive direct expert received weight')
    diag = json.loads((case/'diagnostics.json').read_text())
    matched = diag['baseline_receipt']['model_parameters']
    for key in ('feature_sha256', 'fit_index_sha256', 'sample_weight_sha256', 'rows', 'origins', 'features', 'parameters'):
        if matched['residual'][key] != matched['direct'][key]:
            raise AssertionError('direct/residual budget mismatch: '+key)
    params = matched['direct']['parameters']
    if params['max_iter'] != 64 or params['max_leaf_nodes'] != 3 or params['quantile'] != .5:
        raise AssertionError('changed HGB budget')
    external = receipt['domain'].startswith('DE_KN_')
    if matched['direct']['features'] != (19 if external else 18):
        raise AssertionError('changed feature budget')
    metadata = diag['baseline_receipt']['data_metadata']
    if external:
        required_end = '2017-07-01T00:00:00Z' if phase == 'final' else '2017-01-01T00:00:00Z'
        if metadata['numeric_read_upper_bound_exclusive'] != required_end or metadata['target_fill']:
            raise AssertionError('target read/fill contract failed')
    event = np.load(case/'maturity_events.npz', allow_pickle=False)
    dt, h = float(event['step_hours']), int(event['horizon_steps'])
    total_updates = 0
    for name in ['v14_selected']+variants:
        a = event[name]
        if len(np.unique(a[:, 0])) != len(a) or np.any(a[:, 2] > a[:, 3]+1e-9):
            raise AssertionError('maturity or update uniqueness failed')
        factor = 1. if name == 'v14_selected' else dt
        np.testing.assert_allclose(a[:, 2]-a[:, 1], h*factor, atol=1e-9)
        expected = int((z['origins']+h <= z['origins'][-1]+1e-9).sum())
        if len(a) != expected:
            raise AssertionError('missing or manufactured target feedback')
        if name != 'v14_selected':
            np.testing.assert_allclose(a[:, 4], dt, atol=1e-12)
            if not np.isin(np.round(a[:, 3], 8), np.round(z['origins']*dt, 8)).all():
                raise AssertionError('processing time is not a valid issue clock')
        total_updates += len(a)
    for m in diag['methods']:
        if not m['origin_updates_unique'] or not m['update_maturity_passed'] or m['future_target_uses'] != 0:
            raise AssertionError('runtime timing diagnostics failed')
        if m['variant'] in ['time_direct_h24', 'time_direct_h168', 'time_residual_h168']:
            if m['maximum_recent_age_hours'] >= 24.+1e-8:
                raise AssertionError('expired residual memory')
    runtimes = [dict(seed=receipt['seed'], domain=receipt['domain'], variant=m['variant'],
                    aggregation_seconds=m['candidate_seconds'],
                    shared_baseline_seconds=diag['baseline_receipt']['baseline_fit_seconds'],
                    **diag['baseline_receipt']['metadata']['new_model_timing']) for m in diag['methods']]
    return dict(seed=receipt['seed'], domain=receipt['domain'], methods=len(rows),
                targets=len(target), checked_update_events=total_updates), runtimes


def verify(phase):
    out = ART/phase
    reg = json.loads((ROOT/'config/v15_seed_registry.json').read_text())['marketforge_qtr_energy']
    contract = json.loads((ROOT/'config/v15_external_contract.json').read_text())
    execution = json.loads((out/'execution_lock.json').read_text())
    for name, digest in execution['source_hashes'].items():
        if sha(ROOT/name) != digest:
            raise AssertionError('scientific source changed since phase: '+name)
    expected_seeds = reg['debug'][:1] if phase == 'debug' else reg[phase]
    expected_domains = contract['selected_sites'] + ([] if phase == 'final' else
        ['tetouan_zone1'] if phase == 'debug' else ['tetouan_zone1', 'tetouan_zone2', 'tetouan_zone3'])
    d, s = pd.read_csv(out/'per_seed.csv'), pd.read_csv(out/'state_per_seed.csv')
    if sorted(d.seed.unique()) != sorted(expected_seeds) or sorted(d.domain.unique()) != sorted(expected_domains):
        raise AssertionError('seed/domain registration mismatch')
    if d.duplicated(['seed', 'domain', 'method']).any():
        raise AssertionError('duplicate metric row')
    chosen = (json.loads((HERE/'selected_parameters.json').read_text())['selected_candidate'] if phase == 'final'
              else json.loads((out/'selection.json').read_text())['selected_candidate'] if phase != 'debug'
              else 'time_direct_h24')
    cases, runtimes = [], []
    for seed in expected_seeds:
        for domain in expected_domains:
            case = out/f'{domain}_seed{seed}'
            summary, timing = verify_case(case, phase, chosen, execution['source_hashes'])
            cases.append(summary)
            runtimes.extend(timing)
            local = pd.read_csv(case/'per_seed.csv').sort_values('method').reset_index(drop=True)
            top = d[(d.seed == seed) & (d.domain == domain)].sort_values('method').reset_index(drop=True)
            pd.testing.assert_frame_equal(local, top, check_exact=False, rtol=1e-12, atol=1e-12)
    comparisons, paired, harms = [], [], []
    candidate = 'selected_policy' if phase == 'final' else chosen
    ext = d[d.track == 'external'].pivot(index=['seed', 'domain'], columns='method', values='primary_loss')
    within = ext.groupby('seed').mean()
    if phase != 'debug':
        for ref in ['v11_input', 'residual_endpoint']:
            comparisons.append(dict(candidate=candidate, reference=ref, **contrast(within[candidate], within[ref])))
            paired.extend(dict(seed=int(seed), candidate=candidate, reference=ref,
                               candidate_loss=float(row[candidate]), reference_loss=float(row[ref]),
                               difference=float(row[candidate]-row[ref])) for seed, row in within.iterrows())
        adjusted = holm([r['paired_t_p'] for r in comparisons])
        for row, p in zip(comparisons, adjusted):
            row['holm_p'] = float(p)
    cells = s[s.track == 'external'].groupby(['domain', 'state', 'method']).conditional_loss.mean().unstack('method')
    sites = ext.groupby('domain').mean()
    for ref in ['v11_input', 'residual_endpoint']:
        for domain, row in sites.iterrows():
            harms.append(dict(domain=domain, state='all', reference=ref,
                              relative_harm=float(row[candidate]/row[ref]-1)))
        for (domain, state_id), row in cells.iterrows():
            harms.append(dict(domain=domain, state=str(state_id), reference=ref,
                              relative_harm=float(row[candidate]/row[ref]-1)))
    gates = dict(mean_improvement_vs_v11=bool(within[candidate].mean() <= .995*within.v11_input.mean()),
                 raw_endpoint_harm=bool(within[candidate].mean() <= 1.001*within.residual_endpoint.mean()),
                 primary_holm=bool(comparisons and all(r['holm_p'] < .05 for r in comparisons)),
                 domain_state_harm=bool(max(r['relative_harm'] for r in harms) <= .01+1e-12),
                 matched_direct_budget=True, timing_and_information_contracts=True,
                 new_external_population=phase == 'final', source_and_data_lock=phase == 'final')
    if phase == 'final':
        locked = json.loads((HERE/'pre_final_lock.json').read_text())
        if locked['source_hashes'] != execution['source_hashes'] or locked['final_seeds'] != expected_seeds:
            raise AssertionError('final lock mismatch')
        if sha(HERE/'selected_parameters.json') != locked['selected_parameters_sha256']:
            raise AssertionError('selected parameter digest mismatch')
        if json.loads((out/'final_run_started.json').read_text())['protocol_lock_sha256'] != sha(HERE/'pre_final_lock.json'):
            raise AssertionError('exclusive final receipt mismatch')
        if json.loads((out/'completion.json').read_text())['protocol_lock_sha256'] != sha(HERE/'pre_final_lock.json'):
            raise AssertionError('final completion lock mismatch')
    preserved = baseline_preserved()
    report = dict(phase=phase, verification_passed=True, selected_candidate=chosen,
        candidate_name=candidate, contrasts=comparisons, gates=gates,
        promotion=bool(phase == 'final' and all(gates.values())),
        decision='PROMOTE '+chosen if phase == 'final' and all(gates.values()) else 'KEEP v11_input',
        conditional_seed_count=len(expected_seeds), independent_households=len(contract['selected_sites']),
        independent_unit='computational seed conditional on the same two households',
        final_interpretation=contract['final_evaluation_interpretation'],
        cross_project_population_dependence='same households as Twin; not independent population replication',
        maximum_registered_harm=max(r['relative_harm'] for r in harms),
        checked_cases=len(cases), checked_update_events=sum(r['checked_update_events'] for r in cases),
        preserved=preserved, case_summaries=cases,
        per_seed_sha256=sha(out/'per_seed.csv'), state_per_seed_sha256=sha(out/'state_per_seed.csv'))
    pd.DataFrame(comparisons).to_csv(out/'primary_comparisons.csv', index=False)
    pd.DataFrame(paired).to_csv(out/'paired_primary_rows.csv', index=False)
    pd.DataFrame(harms).to_csv(out/'harm_checks.csv', index=False)
    pd.DataFrame(runtimes).to_csv(out/'runtime_comparisons.csv', index=False)
    dump(out/'independent_verification.json', report)
    print(json.dumps({k:v for k, v in report.items() if k != 'case_summaries'}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['debug', 'development', 'selection', 'final'], required=True)
    verify(parser.parse_args().phase)
