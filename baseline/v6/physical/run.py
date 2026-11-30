"""Physical v6 fixed-protocol runner. Fresh output only, no file previews."""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import time
import unittest
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
import core
from core import ref, legacy, v5

HERE = Path(__file__).resolve().parent


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(clean(x), sort_keys=True).encode()).hexdigest()
def rng(cfg, seed, stream): return np.random.default_rng(np.random.SeedSequence([cfg['seed_entropy'], seed, stream]))
def record_model(m): return {'kind': m.kind, 'coefficients': m.coefficients, 'constrained': m.constrained, 'min_slack': m.min_slack}


def validate_lock():
    lock = json.loads((HERE / 'protocol_lock.json').read_text())
    for rel, expected in lock['files'].items():
        if sha((HERE / rel).resolve()) != expected:
            raise AssertionError(f'Locked file changed: {rel}')
    return lock


def fit_set(cfg, bank, outcomes, ns, gamma):
    sigma, box = cfg['pair_noise_std_kwh'], cfg['gray_box']
    z = v5.response(bank)
    x, a = legacy.response_basis(bank, ns)
    return {
        'gray4': v5.fit_gray(z, outcomes, sigma, 'gray4', box, True, cfg['area_penalty'], cfg['cd_penalty']),
        'gray6': v5.fit_gray(z, outcomes, sigma, 'gray6_soc', box, True, cfg['area_penalty'], cfg['cd_penalty']),
        'gray7': v5.fit_gray(z, outcomes, sigma, 'gray7', box, True, cfg['area_penalty'], cfg['cd_penalty']),
        'old_area': v5.fit_area(x, a, outcomes, sigma, gamma, cfg['area_penalty'])}


def model_predictions(models, menu, ns):
    r = v5.predict(models['gray4'], menu, ns)
    d = np.column_stack([v5.predict(models[k], menu, ns)-r for k in ('gray6', 'gray7')])
    return r, d


def metadata(seed, mechanism, strength, budget, fraction, method, nf, ns_cert=0, nt_cert=0, suite='source_deployment', cell=None):
    used = nf + ns_cert + nt_cert
    if used > budget: raise AssertionError('Observation budget exceeded')
    return {'suite': suite, 'seed': seed, 'mechanism': mechanism, 'strength': strength,
            'total_budget': budget, 'fit_fraction': fraction, 'method': method,
            'cell': cell, 'n_fit_pairs': nf, 'n_source_certificate_pairs': ns_cert,
            'n_target_certificate_pairs': nt_cert, 'n_observed_pairs': used,
            'n_physical_rollouts': 2*used, 'unused_pair_budget': budget-used}


def costs(meta):
    out = []
    for stage, field, environment in (
        ('fit', 'n_fit_pairs', 'source'), ('source_certificate', 'n_source_certificate_pairs', 'source'),
        ('target_certificate', 'n_target_certificate_pairs', 'target')):
        count = int(meta[field])
        out.append({**meta, 'stage': stage, 'observation_environment': environment,
                    'stage_pairs': count, 'stage_physical_rollouts': 2*count})
    if sum(x['stage_pairs'] for x in out) != meta['n_observed_pairs']:
        raise AssertionError('Cost accounting mismatch')
    return out


def menu_means(plan, truth, noise):
    return np.asarray(truth) + np.array([noise[i, :count].mean() for i, count in enumerate(plan.counts)])


def certificate_record(cfg, meta, plan, means, truth, decision, moment):
    weights = decision['weights']; deployed = decision['deployed_weights']
    chosen = plan.reference + plan.directions @ weights
    output = plan.reference + plan.directions @ deployed
    ref_risk = float(plan.weights @ (plan.reference-truth)**2)
    true_delta = float(plan.weights @ ((chosen-truth)**2-(plan.reference-truth)**2))
    true_deployed_delta = float(plan.weights @ ((output-truth)**2-(plan.reference-truth)**2))
    true_g = plan.directions.T @ (plan.weights*(truth-plan.reference))
    contains, stat = core.confidence_diagnostic(moment, true_g)
    full = core.model_weights(plan, weights); full_deployed = core.model_weights(plan, deployed)
    fields = {k: v for k, v in decision.items() if k not in ('weights', 'deployed_weights')}
    return {**meta, **fields, 'allocation': plan.allocation,
            'certificate_scope': 'conditional_fixed_finite_menu_known_gaussian',
            'plan_sha256': digest({'reference': plan.reference, 'directions': plan.directions,
                                   'weights': plan.weights, 'counts': plan.counts, 'method': plan.method}),
            'reference_mse_kwh2': ref_risk, 'candidate_mse_kwh2': float(plan.weights @ (chosen-truth)**2),
            'deployed_mse_kwh2': float(plan.weights @ (output-truth)**2),
            'true_candidate_difference_kwh2': true_delta, 'true_deployed_difference_kwh2': true_deployed_delta,
            'upper_covers_selected_difference': bool(decision['upper'] >= true_delta-1e-12),
            'harmful_adoption': bool(decision['accepted'] and true_delta > 0),
            'margin_failure_adoption': bool(decision['accepted'] and true_delta >= -cfg['practical_mse_margin_kwh2']),
            'confidence_event_contains_truth': contains, 'confidence_event_statistic': stat,
            'lambda_soc': full[0], 'lambda_full': full[1],
            'deployed_lambda_soc': full_deployed[0], 'deployed_lambda_full': full_deployed[1]}


def audit_menu(meta, plan, means, data_id):
    out = []
    for i, count in enumerate(plan.counts):
        out.append({**meta, 'data_id': data_id, 'menu_index': i, 'replications': int(count),
                    'weight': plan.weights[i], 'reference': plan.reference[i],
                    'd_soc': plan.directions[i, 0] if plan.directions.shape[1] == 2 else None,
                    'd_full': plan.directions[i, -1], 'observed_mean': means[i],
                    'counts_fixed_before_outcomes': True})
    return out


def run_seed(cfg, seed):
    sigma, box = cfg['pair_noise_std_kwh'], cfg['gray_box']
    ns = ref.anchor_system()[-1]
    bank = ref.make_bank(rng(cfg, seed, 10), cfg['fit_bank_pairs'])
    design = ref.make_bank(rng(cfg, seed, 11), cfg['unlabeled_design_pairs'])
    x, a = legacy.response_basis(design, ns)
    gamma, orth = legacy.residualize(x, a)
    fit_noise = rng(cfg, seed, 14).normal(0, sigma, len(bank.s0))
    menu = ref.make_bank(rng(cfg, seed, 20), cfg['certificate_menu_size'])
    weights = np.full(len(menu.s0), 1/len(menu.s0))
    # A fixed-size independent table avoids output-dependent random streams.
    source_noise = rng(cfg, seed, 21).normal(0, sigma, (len(menu.s0), max(cfg['total_budgets'])))
    pilot_cfg = cfg['target_pilot']
    pilot_menu = ref.make_bank(rng(cfg, seed, 40), pilot_cfg['menu_size'])
    pilot_weights = np.full(len(pilot_menu.s0), 1/len(pilot_menu.s0))
    pilot_noise = rng(cfg, seed, 41).normal(0, sigma, (len(pilot_menu.s0), pilot_cfg['total_budget']))
    pending, certificates, target_rows, menu_rows, cost_rows, queries, model_rows, geometry = [], [], [], [], [], [], [], []
    source_plans, pilot_plans, fit_cache = [], [], {}
    # All directions and all replication allocations are fixed before menu labels.
    for mechanism, strength in cfg['mechanisms'].items():
        outcomes = legacy.residual_response(bank, strength) + fit_noise
        for i, value in enumerate(outcomes):
            queries.append({'seed': seed, 'mechanism': mechanism, 'data_id': 'fit', 'menu_index': i,
                            'replication': 0, 'observed_residual_kwh': value})
        fit_sizes = set(cfg['total_budgets'])
        fit_sizes.update(int(b*f) for b in cfg['total_budgets'] for f in cfg['fit_fractions'])
        fit_sizes.add(int(pilot_cfg['total_budget']*pilot_cfg['fit_fraction']))
        models = {n: fit_set(cfg, legacy.subset(bank, np.arange(n)), outcomes[:n], ns, gamma) for n in sorted(fit_sizes)}
        fit_cache[mechanism] = models
        for budget in cfg['total_budgets']:
            for name, m in [('frozen_base', v5.Model('old', np.zeros(ns.shape[1])))] + [('allfit_'+k, models[budget][k]) for k in ('gray4', 'gray7', 'old_area')]:
                nf = 0 if name == 'frozen_base' else budget
                meta = metadata(seed, mechanism, strength, budget, 1., name, nf)
                pending.append((meta, m)); cost_rows += costs(meta)
                model_rows.append({**meta, **record_model(m)})
            for fraction in cfg['fit_fractions']:
                nf = int(budget*fraction); nc = budget-nf
                fitted = models[nf]
                r, d = model_predictions(fitted, menu, ns)
                for name, m in [('split_gray4_reference', fitted['gray4']), ('split_gray7_unchecked', fitted['gray7'])]:
                    meta = metadata(seed, mechanism, strength, budget, fraction, name, nf)
                    pending.append((meta, m)); cost_rows += costs(meta)
                    model_rows.append({**meta, **record_model(m)})
                for method in cfg['certificate_methods']:
                    plan = core.make_plan(r, d, weights, sigma, nc, method)
                    meta = metadata(seed, mechanism, strength, budget, fraction, method, nf, ns_cert=nc)
                    source_plans.append((meta, plan, fitted))
        budget, fraction = pilot_cfg['total_budget'], pilot_cfg['fit_fraction']
        nf = int(budget*fraction); nc = budget-nf
        fitted = models[nf]
        for cell, (target, _) in legacy.factorial_banks(pilot_menu).items():
            core.v5.validate_box(target, box)
            for environment, cert_bank in [('source', pilot_menu), ('target', target)]:
                r, d = model_predictions(fitted, cert_bank, ns)
                for method in pilot_cfg['methods']:
                    plan = core.make_plan(r, d, pilot_weights, sigma, nc, method)
                    name = ('source_transferred__' if environment == 'source' else 'target_revalidated__') + method
                    meta = metadata(seed, mechanism, strength, budget, fraction, name, nf,
                                    ns_cert=nc if environment == 'source' else 0,
                                    nt_cert=nc if environment == 'target' else 0,
                                    suite='target_deployment', cell=cell)
                    pilot_plans.append((meta, plan, fitted, environment, method))
    source_truths = {m: legacy.residual_response(menu, strength) for m, strength in cfg['mechanisms'].items()}
    for meta, plan, fitted in source_plans:
        truth = source_truths[meta['mechanism']]
        means = menu_means(plan, truth, source_noise)
        decision, moment = core.decide(plan, means, sigma, cfg['certificate_alpha'], cfg['practical_mse_margin_kwh2'], cfg['direction2_grid_denominator'])
        cert_meta = {**meta, 'suite': 'source_certificate', 'cell': 'fixed_source_menu'}
        row = certificate_record(cfg, cert_meta, plan, means, truth, decision, moment)
        certificates.append(row); menu_rows += audit_menu(cert_meta, plan, means, 'source_menu')
        cost_rows += costs(meta)
        chosen = v5.mix_models(fitted['gray4'], [fitted['gray6'], fitted['gray7']], core.model_weights(plan, decision['deployed_weights']), box)
        pending.append(({**meta, 'accepted': decision['accepted']}, chosen))
        model_rows.append({**meta, **record_model(chosen), 'deployed_direction_weights': core.model_weights(plan, decision['deployed_weights'])})
        if plan.directions.shape[1] == 2:
            geometry.append({**cert_meta, 'minimum_eigenvalue': row['minimum_eigenvalue'], 'maximum_eigenvalue': row['maximum_eigenvalue'],
                             'eigenvalue_ratio': row['minimum_eigenvalue']/row['maximum_eigenvalue'] if row['maximum_eigenvalue'] > 0 else None,
                             'critical_df': row['critical_df']})
    # The query table stores shared simulator observations; each arm's counts in
    # menu_audit identify exactly which prefixes it consumes and pays for.
    for mechanism, truth in source_truths.items():
        plans = [p for m, p, _ in source_plans if m['mechanism'] == mechanism]
        for i in range(len(truth)):
            for j in range(max(int(p.counts[i]) for p in plans)):
                queries.append({'seed': seed, 'mechanism': mechanism, 'data_id': 'source_menu', 'menu_index': i,
                                'replication': j, 'observed_residual_kwh': truth[i]+source_noise[i, j]})
    target_banks = legacy.factorial_banks(pilot_menu)
    pilot_truths = {}
    for mechanism, strength in cfg['mechanisms'].items():
        pilot_truths[(mechanism, 'source')] = legacy.residual_response(pilot_menu, strength)
        for cell, (target, degraded) in target_banks.items():
            pilot_truths[(mechanism, cell)] = legacy.residual_response(target, strength, degraded)
    for meta, plan, fitted, environment, method in pilot_plans:
        cell = meta['cell']; mechanism = meta['mechanism']
        key = 'source' if environment == 'source' else cell
        truth = pilot_truths[(mechanism, key)]
        means = menu_means(plan, truth, pilot_noise)
        decision, moment = core.decide(plan, means, sigma, cfg['certificate_alpha'], cfg['practical_mse_margin_kwh2'], cfg['direction2_grid_denominator'])
        actual_cert = certificate_record(cfg, meta, plan, means, truth, decision, moment)
        target = target_banks[cell][0]
        target_truth = pilot_truths[(mechanism, cell)]
        tr, td = model_predictions(fitted, target, ns)
        full = core.model_weights(plan, decision['weights']); deployed = core.model_weights(plan, decision['deployed_weights'])
        pred, issued = tr+td@full, tr+td@deployed
        evaluated_delta = float(pilot_weights@((pred-target_truth)**2-(tr-target_truth)**2))
        evaluated_deployed_delta = float(pilot_weights@((issued-target_truth)**2-(tr-target_truth)**2))
        applies = environment == 'target' or cell == 'matched'
        target_rows.append({**actual_cert, 'base_method': method, 'certificate_environment': environment,
                            'bound_applies_to_target_menu': applies,
                            'target_reference_mse_kwh2': float(pilot_weights@(tr-target_truth)**2),
                            'target_candidate_mse_kwh2': float(pilot_weights@(pred-target_truth)**2),
                            'target_deployed_mse_kwh2': float(pilot_weights@(issued-target_truth)**2),
                            'target_candidate_difference_kwh2': evaluated_delta,
                            'target_deployed_difference_kwh2': evaluated_deployed_delta,
                            'target_harmful_adoption': bool(decision['accepted'] and evaluated_delta > 0),
                            'target_margin_failure_adoption': bool(decision['accepted'] and evaluated_delta >= -cfg['practical_mse_margin_kwh2']),
                            'target_upper_covers_difference_diagnostic': bool(decision['upper'] >= evaluated_delta-1e-12)})
        data_id = 'pilot_'+key
        menu_rows += audit_menu({**meta, 'suite': 'target_menu'}, plan, means, data_id)
        cost_rows += costs(meta)
        chosen = v5.mix_models(fitted['gray4'], [fitted['gray6'], fitted['gray7']], deployed, box)
        pending.append(({**meta, 'accepted': decision['accepted']}, chosen))
        model_rows.append({**meta, **record_model(chosen), 'deployed_direction_weights': deployed})
    for (mechanism, key), truth in pilot_truths.items():
        matching = [p for meta, p, _, env, _ in pilot_plans if meta['mechanism'] == mechanism and
                    (('source' if env == 'source' else meta['cell']) == key)]
        if not matching: continue
        for i in range(len(truth)):
            for j in range(max(int(p.counts[i]) for p in matching)):
                queries.append({'seed': seed, 'mechanism': mechanism, 'data_id': 'pilot_'+key,
                                'menu_index': i, 'replication': j, 'observed_residual_kwh': truth[i]+pilot_noise[i, j]})
    # Same-total source-fit controls for the target pilot, with no target labels.
    for mechanism, strength in cfg['mechanisms'].items():
        budget, fraction = pilot_cfg['total_budget'], pilot_cfg['fit_fraction']
        nf = int(budget*fraction); fitted = fit_cache[mechanism]
        controls = [('frozen_base', v5.Model('old', np.zeros(ns.shape[1])), 0),
                    ('split_gray4_reference', fitted[nf]['gray4'], nf), ('split_gray7_unchecked', fitted[nf]['gray7'], nf)]
        controls += [('allfit_'+k, fitted[budget][k], budget) for k in ('gray4', 'gray7', 'old_area')]
        for cell, (target, _) in target_banks.items():
            truth = pilot_truths[(mechanism, cell)]
            for name, model, used in controls:
                meta = metadata(seed, mechanism, strength, budget, 1. if used == budget else fraction, name, used,
                                suite='target_deployment', cell=cell)
                pending.append((meta, model)); cost_rows += costs(meta)
                model_rows.append({**meta, **record_model(model)})
                pred = v5.predict(model, target, ns)
                target_rows.append({**meta, 'base_method': name, 'certificate_environment': 'none',
                                    'bound_applies_to_target_menu': False, 'accepted': None,
                                    'target_deployed_mse_kwh2': float(pilot_weights@(pred-truth)**2)})
    # All decisions complete before creation of the continuous-distribution test bank.
    test = ref.make_bank(rng(cfg, seed, 30), cfg['test_pairs_per_cell'])
    deployment = []
    for cell, (target, degraded) in legacy.factorial_banks(test).items():
        v5.validate_box(target, box)
        for meta, model in pending:
            if meta['cell'] is not None and meta['cell'] != cell: continue
            deployment.append({**meta, 'cell': cell, 'constrained': model.constrained,
                               'constraint_min_slack': model.min_slack,
                               **v5.evaluate(model, target, meta['strength'], degraded, ns)})
    return deployment, certificates, target_rows, menu_rows, cost_rows, queries, model_rows, geometry, {
        'seed': seed, 'all_allocations_fixed_before_menu_outcomes': True,
        'source_and_target_certification_equal_total_budget': True,
        'learner_received_mechanism_or_degradation_flag': False,
        'test_created_after_all_decisions': True, 'unlabeled_residualization': orth,
        'source_fit_bank_sha256': digest({'s0': bank.s0, 'temperature': bank.temperature, 'u0': bank.u0, 'u1': bank.u1})}


def summary(values):
    a = np.asarray(values, dtype=float); a = a[np.isfinite(a)]
    n = len(a)
    if not n: return {'n': 0, 'mean': None, 'sd': None, 'ci_low': None, 'ci_high': None}
    mean = float(a.mean()); sd = float(a.std(ddof=1)) if n > 1 else 0.
    half = float(t.ppf(.975, n-1)*sd/np.sqrt(n)) if n > 1 else np.nan
    return {'n': n, 'mean': mean, 'sd': sd, 'ci_low': mean-half, 'ci_high': mean+half}


def aggregates(deployment, certificate, target):
    aggregates, paired = [], []
    metric_sets = [
        (deployment, ['response_mae_kwh', 'response_mse_kwh2', 'trajectory_mae_kwh', 'operating_violation_rate', 'increment_violation_rate']),
        (certificate, ['deployed_mse_kwh2', 'reference_mse_kwh2', 'accepted', 'harmful_adoption', 'upper_covers_selected_difference', 'radius', 'standard_error', 'continuous_minus_grid_upper']),
        (target.assign(suite='target_menu'), ['target_deployed_mse_kwh2', 'target_deployed_difference_kwh2', 'accepted', 'target_harmful_adoption'])]
    keys = ['suite', 'mechanism', 'total_budget', 'fit_fraction', 'cell', 'method']
    for data, metrics in metric_sets:
        for key, group in data.groupby(keys, sort=True):
            for metric in metrics:
                if metric not in group or not group[metric].notna().any(): continue
                aggregates.append({**dict(zip(keys, key)), 'metric': metric, **summary(group[metric].astype(float))})

    def add_pair(base, a, b, metric, candidate, reference, fraction):
        if len(a) != len(b) or not a.index.equals(b.index):
            a, b = a.align(b, join='inner')
        difference = a.astype(float)-b.astype(float)
        paired.append({**base, 'fit_fraction': fraction, 'candidate': candidate, 'reference': reference, 'metric': metric,
                       'candidate_mean': float(a.mean()), 'reference_mean': float(b.mean()),
                       'relative_change_percent': float(100*(a.mean()/b.mean()-1)) if b.mean() != 0 else None,
                       'wins': int((difference < -1e-13).sum()), 'losses': int((difference > 1e-13).sum()),
                       'ties': int((abs(difference) <= 1e-13).sum()), **summary(difference)})

    iso_pairs = [('direction1_one_sided_'+a, 'direction1_two_sided_'+a) for a in ('uniform', 'contrast')]
    iso_pairs += [('direction1_one_sided_contrast', 'direction1_one_sided_uniform'),
                  ('frozen_gray7_contrast', 'frozen_gray7_uniform'),
                  ('direction2_trace_continuous', 'direction2_trace_grid'),
                  ('direction2_trace_grid', 'direction2_uniform_grid')]
    for (suite, mechanism, budget, cell), group in deployment.groupby(['suite', 'mechanism', 'total_budget', 'cell'], sort=True):
        base = {'suite': suite, 'mechanism': mechanism, 'total_budget': budget, 'cell': cell}
        metrics = ['response_mae_kwh', 'response_mse_kwh2', 'trajectory_mae_kwh']
        for fraction, part in group.groupby('fit_fraction', sort=True):
            candidate_names = [m for m in part.method.unique() if m.startswith(('direction', 'frozen_gray7', 'source_transferred__', 'target_revalidated__'))]
            pairs = [(m, ref_name) for m in candidate_names for ref_name in ('allfit_gray4', 'allfit_gray7', 'allfit_old_area')]
            pairs += [(m, 'split_gray4_reference') for m in candidate_names]
            pairs += iso_pairs if suite == 'source_deployment' else [(m, m.replace('target_revalidated__', 'source_transferred__')) for m in candidate_names if m.startswith('target_revalidated__')]
            for a_name, b_name in pairs:
                aa = part[part.method == a_name].set_index('seed').sort_index()
                bb_source = group if b_name.startswith('allfit') else part
                bb = bb_source[bb_source.method == b_name].set_index('seed').sort_index()
                if aa.empty or bb.empty: continue
                for metric in metrics: add_pair(base, aa[metric], bb[metric], metric, a_name, b_name, fraction)
    for (mechanism, budget, fraction), group in certificate.groupby(['mechanism', 'total_budget', 'fit_fraction'], sort=True):
        base = {'suite': 'source_certificate', 'mechanism': mechanism, 'total_budget': budget, 'cell': 'fixed_source_menu'}
        for a_name, b_name in iso_pairs:
            a = group[group.method == a_name].set_index('seed').sort_index()
            b = group[group.method == b_name].set_index('seed').sort_index()
            for metric in ('deployed_mse_kwh2', 'accepted', 'radius', 'standard_error'):
                add_pair(base, a[metric].astype(float), b[metric].astype(float), metric, a_name, b_name, fraction)
    for (mechanism, cell), group in target.groupby(['mechanism', 'cell'], sort=True):
        base = {'suite': 'target_menu', 'mechanism': mechanism, 'total_budget': int(group.total_budget.iloc[0]), 'cell': cell}
        for a_name in [m for m in group.method.unique() if m.startswith('target_revalidated__')]:
            a = group[group.method == a_name].set_index('seed').sort_index()
            for b_name in (a_name.replace('target_revalidated__', 'source_transferred__'), 'allfit_gray4', 'allfit_gray7', 'allfit_old_area', 'split_gray4_reference'):
                b = group[group.method == b_name].set_index('seed').sort_index()
                add_pair(base, a.target_deployed_mse_kwh2, b.target_deployed_mse_kwh2,
                         'target_deployed_mse_kwh2', a_name, b_name, float(a.fit_fraction.iloc[0]))
    return pd.DataFrame(aggregates), pd.DataFrame(paired)


def verify_tables(deployment, certificate, target, menu, costs_df, queries):
    if (deployment.n_observed_pairs > deployment.total_budget).any(): raise AssertionError('Budget exceeded')
    if not (deployment.n_physical_rollouts == 2*deployment.n_observed_pairs).all(): raise AssertionError('Rollout accounting')
    constrained = deployment[deployment.constrained]
    if constrained.increment_violation_rate.max() > 0 or constrained.operating_violation_rate.max() > 0:
        raise AssertionError('Constrained prediction violation')
    if deployment.anchor_max_change_kwh.max() > 1e-10: raise AssertionError('Anchor changed')
    query_keys = ['seed', 'mechanism', 'data_id', 'menu_index', 'replication']
    if queries.duplicated(query_keys).any(): raise AssertionError('Duplicated query identifier')
    lookup = {key: g.sort_values('replication').observed_residual_kwh.to_numpy()
              for key, g in queries.groupby(query_keys[:-1], sort=False)}
    maximum_error = 0.
    for row in menu.itertuples(index=False):
        values = lookup[(row.seed, row.mechanism, row.data_id, row.menu_index)]
        if len(values) < row.replications: raise AssertionError('Unrecorded query consumed')
        maximum_error = max(maximum_error, abs(values[:row.replications].mean()-row.observed_mean))
    if maximum_error > 1e-12: raise AssertionError('Menu mean reconstruction failed')
    continuous = certificate[certificate.method == 'direction2_trace_continuous']
    if continuous.continuous_minus_grid_upper.max() > 1e-12: raise AssertionError('Continuous bound worse than grid')
    # Matched target/source data and designs are identical by construction.
    matched = target[(target.cell == 'matched') & target.method.str.contains('__')]
    pivot = matched.pivot(index=['seed', 'mechanism', 'base_method'], columns='certificate_environment', values='target_deployed_mse_kwh2')
    if np.max(abs(pivot.source-pivot.target)) > 1e-12: raise AssertionError('Matched target/source parity failed')
    for _, g in costs_df.groupby(['suite', 'seed', 'mechanism', 'total_budget', 'fit_fraction', 'method', 'cell'], dropna=False):
        if g.stage_pairs.sum() != g.n_observed_pairs.iloc[0]: raise AssertionError('Stage costs do not sum')
    return {'maximum_menu_mean_reconstruction_error': maximum_error,
            'constrained_prediction_increment_violations': 0,
            'constrained_prediction_operating_violations': 0,
            'continuous_no_worse_than_grid': True, 'target_matched_parity': True,
            'query_identifiers_unique': True, 'budget_and_rollout_accounting': True}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output', required=True, type=Path); parser.add_argument('--debug', action='store_true')
    args = parser.parse_args(); output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter(); cfg = json.loads((HERE/'protocol.json').read_text()); validate_lock()
    if args.debug: cfg['seeds'] = cfg['debug_seeds']
    (output/'RUN_START.json').write_text(json.dumps({'started_utc': datetime.now(timezone.utc).isoformat(), 'debug': args.debug,
        'protocol_lock_sha256': sha(HERE/'protocol_lock.json')}, indent=2)+'\n')
    (output/'protocol.json').write_text(json.dumps(cfg, indent=2)+'\n')
    import test_invariants
    log = io.StringIO(); result = unittest.TextTestRunner(stream=log, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_invariants))
    (output/'invariant_tests.txt').write_text(log.getvalue())
    if not result.wasSuccessful(): raise RuntimeError('Invariant tests failed')
    collections = [[] for _ in range(9)]
    for seed in cfg['seeds']:
        returned = run_seed(cfg, seed)
        for target_list, rows in zip(collections[:-1], returned[:-1]): target_list.extend(rows)
        collections[-1].append(returned[-1]); print(f'Physical v6 seed {seed} completed', flush=True)
    deployment, certificate, target, menu, costs_df, queries, model_rows, geometry = [pd.DataFrame(x) for x in collections[:-1]]
    diagnostics = verify_tables(deployment, certificate, target, menu, costs_df, queries)
    aggregate, paired = aggregates(deployment, certificate, target)
    tables = {'per_seed.csv': deployment, 'certificate_per_seed.csv': certificate, 'target_menu_per_seed.csv': target,
              'menu_audit.csv': menu, 'observation_costs.csv': costs_df, 'query_ledger.csv': queries,
              'geometry_audit.csv': geometry, 'aggregate.csv': aggregate, 'paired.csv': paired}
    for name, data in tables.items(): data.to_csv(output/name, index=False, float_format='%.17g', lineterminator='\n')
    (output/'fitted_models.json').write_text(json.dumps(clean(collections[6]), indent=2)+'\n')
    (output/'design_audit.json').write_text(json.dumps(clean(collections[8]), indent=2)+'\n')
    report = {'status': 'passed', 'debug': args.debug, 'seeds': cfg['seeds'], 'tests_run': result.testsRun,
              'deployment_rows': len(deployment), 'source_certificate_rows': len(certificate), 'target_menu_rows': len(target),
              'source_adoptions': int(certificate.accepted.sum()), 'source_harmful_adoptions': int(certificate.harmful_adoption.sum()),
              'target_revalidated_adoptions': int(target[target.certificate_environment == 'target'].accepted.sum()),
              'target_revalidated_harmful_adoptions': int(target[target.certificate_environment == 'target'].target_harmful_adoption.sum()),
              'source_transferred_target_harmful_adoptions': int(target[target.certificate_environment == 'source'].target_harmful_adoption.sum()),
              'diagnostics': diagnostics, 'elapsed_seconds': time.perf_counter()-started,
              'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__,
              'csv_sha256': {name: sha(output/name) for name in sorted(tables)}}
    (output/'summary.json').write_text(json.dumps(clean(report), indent=2)+'\n')
    print(json.dumps(clean(report), indent=2), flush=True)


if __name__ == '__main__': main()
