"""Physical v8: acquisition-matched candidate families and target-budget frontier."""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t, binomtest
import core
from core import ref, legacy, v5

HERE = Path(__file__).resolve().parent
GRAIN = ['seed', 'mechanism', 'cell', 'method']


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
def model_record(m): return {'kind': m.kind, 'coefficients': m.coefficients, 'constrained': m.constrained, 'minimum_slack': m.min_slack}


def bank_record(bank):
    return {field: getattr(bank, field) for field in ('s0', 'temperature', 'u0', 'u1')}


def validate_lock():
    lock = json.loads((HERE/'protocol_lock.json').read_text())
    for rel, expected in lock['files'].items():
        if sha((HERE/rel).resolve()) != expected:
            raise AssertionError(f'Locked experimental file changed: {rel}')
    versions = {'python': platform.python_version(), 'numpy': np.__version__,
                'scipy': scipy.__version__, 'pandas': pd.__version__}
    if versions != lock['runtime_versions']:
        raise AssertionError('Locked runtime versions changed')
    return lock


def metadata(cfg, seed, mechanism, cell, method, source_fit, target_fit, target_audit,
             reference_method=None):
    used = source_fit+target_fit+target_audit
    if min(source_fit, target_fit, target_audit) < 0 or used > cfg['total_budget']:
        raise AssertionError('Invalid observation budget')
    if target_fit+target_audit > cfg['target_total_pairs']:
        raise AssertionError('Target budget exceeded')
    return {'seed': seed, 'mechanism': mechanism, 'cell': cell, 'method': method,
            'budget_cap_pairs': cfg['total_budget'], 'reference_method': reference_method,
            'n_source_fit_pairs': source_fit, 'n_target_fit_pairs': target_fit,
            'n_target_audit_pairs': target_audit, 'n_target_observed_pairs': target_fit+target_audit,
            'n_observed_pairs': used, 'n_physical_rollouts': 2*used,
            'unused_pair_budget': cfg['total_budget']-used,
            'diagnostic_unused_source': method in ('common_k1_uniform', 'common_k2_uniform',
                'common_k1_alpha4_uniform', 'common_k2_alpha4_uniform'),
            'acquisition_matched_diagnostic': method.startswith('common_')}


def cost_rows(meta):
    return [{**meta, 'stage': stage, 'stage_pairs': int(meta[field]),
             'stage_physical_rollouts': 2*int(meta[field])}
            for stage, field in [('source_fit', 'n_source_fit_pairs'),
                                 ('target_fit', 'n_target_fit_pairs'),
                                 ('target_audit', 'n_target_audit_pairs')]]


def fit_gray(cfg, bank, outcomes):
    return core.fit_models(bank, outcomes, cfg['pair_noise_std_kwh'], cfg['gray_box'],
                           cfg['area_penalty'], cfg['cd_penalty'])


def add_query_rows(rows, seed, mechanism, data_id, outcomes):
    for i, y in enumerate(outcomes):
        rows.append({'seed': seed, 'mechanism': mechanism, 'data_id': data_id,
                     'point_index': i, 'replication': 0, 'observed_residual_kwh': y})


def run_seed(cfg, seed):
    sigma, box = cfg['pair_noise_std_kwh'], cfg['gray_box']
    ns = ref.anchor_system()[-1]
    source = ref.make_bank(rng(cfg, seed, 10), cfg['total_budget'])
    design = ref.make_bank(rng(cfg, seed, 11), cfg['unlabeled_design_pairs'])
    x_design, a_design = legacy.response_basis(design, ns)
    gamma, _ = legacy.residualize(x_design, a_design)
    source_noise = rng(cfg, seed, 14).normal(0, sigma, len(source.s0))
    target_base = ref.make_bank(rng(cfg, seed, 20), cfg['target_total_pairs'])
    target_noise = rng(cfg, seed, 21).normal(0, sigma, len(target_base.s0))
    audit_base = ref.make_bank(rng(cfg, seed, 30), cfg['audit_menu_size'])
    audit_noise = rng(cfg, seed, 31).normal(0, sigma, (len(audit_base.s0), cfg['target_total_pairs']))
    target_banks = legacy.factorial_banks(target_base)
    audit_banks = legacy.factorial_banks(audit_base)
    weights = np.full(len(audit_base.s0), 1/len(audit_base.s0))
    frozen = core.frozen_physics(box)
    pending, planned, queries, model_records, costs, provenance, bank_hashes = [], [], [], [], [], [], []
    sources = {}
    bank_hashes.append({'seed': seed, 'data_id': 'source_fit', 'sha256': digest(bank_record(source))})
    for cell in cfg['cells']:
        for label, bank in [('target_fit', target_banks[cell][0]), ('target_audit', audit_banks[cell][0])]:
            v5.validate_box(bank, box)
            bank_hashes.append({'seed': seed, 'data_id': label+':'+cell, 'sha256': digest(bank_record(bank))})

    def add_model(meta, model):
        pending.append((meta, model))
        costs.extend(cost_rows(meta))
        model_records.append({**meta, **model_record(model)})

    # PHASE 1: source/target training only. Every audit plan is immutable before
    # any audit outcome is constructed or consumed in PHASE 2 below.
    for mechanism, strength in cfg['mechanisms'].items():
        source_y = legacy.residual_response(source, strength)+source_noise
        add_query_rows(queries, seed, mechanism, 'source_fit', source_y)
        source72_bank = legacy.subset(source, np.arange(cfg['source_prefix_pairs']))
        source72_y = source_y[:cfg['source_prefix_pairs']]
        s72 = fit_gray(cfg, source72_bank, source72_y)
        s144 = fit_gray(cfg, source, source_y)
        x, a = legacy.response_basis(source, ns)
        old_area = v5.fit_area(x, a, source_y, sigma, gamma, cfg['area_penalty'])
        sources[mechanism] = s72
        for cell in cfg['cells']:
            target, degraded = target_banks[cell]
            target_y = legacy.residual_response(target, strength, degraded)+target_noise
            add_query_rows(queries, seed, mechanism, 'target_fit:'+cell, target_y)
            nt = cfg['target_split_fit_pairs']
            small_target = legacy.subset(target, np.arange(nt))
            t36 = fit_gray(cfg, small_target, target_y[:nt])
            t72 = fit_gray(cfg, target, target_y)
            t48 = fit_gray(cfg, legacy.subset(target, np.arange(48)), target_y[:48])
            t60 = fit_gray(cfg, legacy.subset(target, np.arange(60)), target_y[:60])
            p36 = fit_gray(cfg, core.concatenate_banks(source72_bank, small_target),
                           np.r_[source72_y, target_y[:nt]])
            p72 = fit_gray(cfg, core.concatenate_banks(source72_bank, target), np.r_[source72_y, target_y])
            controls = [('frozen_base', frozen, 0, 0),
                        ('source144_gray4', s144['gray4'], 144, 0),
                        ('source144_gray7', s144['gray7'], 144, 0),
                        ('source144_old_area', old_area, 144, 0),
                        ('source72_gray4', s72['gray4'], 72, 0),
                        ('source72_gray7', s72['gray7'], 72, 0),
                        ('target72_gray4', t72['gray4'], 0, 72),
                        ('target72_gray7', t72['gray7'], 0, 72),
                        ('pooled72_72_gray4', p72['gray4'], 72, 72),
                        ('pooled72_72_gray7', p72['gray7'], 72, 72),
                        ('pooled72_36_gray7_unchecked', p36['gray7'], 72, 36),
                        ('target36_gray7_unchecked', t36['gray7'], 0, 36),
                        ('target48_gray7_unchecked', t48['gray7'], 0, 48),
                        ('target60_gray7_unchecked', t60['gray7'], 0, 60)]
            for name, model, nsource, ntarget in controls:
                add_model(metadata(cfg, seed, mechanism, cell, name, nsource, ntarget, 0), model)
            audit_models = [
                ('source72_targetaudit72_gray4ref', s72['gray4'], 'source72_gray4',
                 [s72['gray7']], ['source72_gray7'], 72, 0, 72),
                ('source72_targetaudit72_frozenref', frozen, 'frozen_base',
                 [s72['gray7']], ['source72_gray7'], 72, 0, 72),
                ('pooled72_36_targetaudit36_frozenref', frozen, 'frozen_base',
                 [p36['gray7']], ['pooled72_36_gray7'], 72, 36, 36),
                ('target36_audit36_frozenref', frozen, 'frozen_base',
                 [t36['gray7']], ['target36_gray7'], 0, 36, 36),
                ('family4_fit36_audit36_frozenref', frozen, 'frozen_base',
                 [p36['gray4'], p36['gray7'], t36['gray4'], t36['gray7']],
                 cfg['family4_candidates'], 72, 36, 36)]
            # The acquisition-matched diagnostic always buys source72, even
            # when K1/K2 do not consume it. Deployable target-only arms never
            # inherit this artificial diagnostic cost.
            audit_models += [
                ('target36_audit36_uniform', frozen, 'frozen_base',
                 [t36['gray7']], ['target36_gray7'], 0, 36, 36),
                ('target48_audit24_uniform', frozen, 'frozen_base',
                 [t48['gray7']], ['target48_gray7'], 0, 48, 24),
                ('target60_audit12_uniform', frozen, 'frozen_base',
                 [t60['gray7']], ['target60_gray7'], 0, 60, 12),
                ('common_k1_uniform', frozen, 'frozen_base',
                 [t36['gray7']], ['target36_gray7'], 72, 36, 36),
                ('common_k2_uniform', frozen, 'frozen_base',
                 [t36['gray7'], t36['gray4']], ['target36_gray7', 'target36_gray4'], 72, 36, 36),
                ('common_k4_uniform', frozen, 'frozen_base',
                 [t36['gray7'], t36['gray4'], p36['gray7'], p36['gray4']],
                 ['target36_gray7', 'target36_gray4', 'pooled72_36_gray7', 'pooled72_36_gray4'], 72, 36, 36),
                ('common_k1_alpha4_uniform', frozen, 'frozen_base',
                 [t36['gray7']], ['target36_gray7'], 72, 36, 36),
                ('common_k2_alpha4_uniform', frozen, 'frozen_base',
                 [t36['gray7'], t36['gray4']], ['target36_gray7', 'target36_gray4'], 72, 36, 36)]
            menu = audit_banks[cell][0]
            for name, reference, reference_name, candidates, names, nsource, ntarget, naudit in audit_models:
                meta = metadata(cfg, seed, mechanism, cell, name, nsource, ntarget, naudit, reference_name)
                r = v5.predict(reference, menu, ns)
                pred = np.column_stack([v5.predict(m, menu, ns) for m in candidates])
                plan = core.make_plan(r, pred, names, weights, sigma, naudit, cfg['certificate_alpha'],
                    allocation='uniform' if name.endswith('_uniform') else 'adaptive',
                    certificate_tests=4 if '_alpha4_' in name else None)
                plan_hash = digest({'reference': plan.reference, 'directions': plan.directions,
                                    'weights': plan.weights, 'counts': plan.counts,
                                    'names': plan.candidate_names, 'alpha': plan.alpha_family,
                                    'certificate_tests': plan.certificate_tests})
                planned.append((meta, reference, candidates, plan, plan_hash))
                provenance.append({**meta, 'source_fit_data_id': 'source_fit' if nsource else None,
                                   'target_fit_data_id': 'target_fit:'+cell if ntarget else None,
                                   'audit_data_id': 'target_audit:'+cell,
                                   'fit_audit_data_ids_disjoint': True,
                                   'allocation_fixed_before_audit_outcomes': True,
                                   'candidate_family_fixed_before_audit_outcomes': True,
                                   'plan_sha256': plan_hash})

    certificates, candidate_certificates, menu_audit = [], [], []
    audit_truths = {(mechanism, cell): legacy.residual_response(audit_banks[cell][0], strength,
                      audit_banks[cell][1]) for mechanism, strength in cfg['mechanisms'].items()
                    for cell in cfg['cells']}
    # PHASE 2: independent audit outcomes; no calls to any fitting function.
    for meta, reference, candidates, plan, plan_hash in planned:
        truth = audit_truths[(meta['mechanism'], meta['cell'])]
        means = truth+np.array([audit_noise[i, :n].mean() for i, n in enumerate(plan.counts)])
        result = core.decide(plan, means, sigma, cfg['practical_mse_margin_kwh2'])
        true_g = plan.directions.T @ (plan.weights*(truth-plan.reference))
        event_each = result['moment']-true_g <= result['critical']*np.sqrt(result['variance'])+1e-12
        j = result['selected_index']
        reference_mse = float(weights @ (plan.reference-truth)**2)
        for k, name in enumerate(plan.candidate_names):
            lam = result['candidate_lambda'][k]
            candidate_prediction = plan.reference+lam*plan.directions[:, k]
            candidate_mse = float(weights @ (candidate_prediction-truth)**2)
            delta = candidate_mse-reference_mse
            candidate_certificates.append({**meta, 'candidate_name': name, 'candidate_index': k,
                'selected': k == j, 'family_size': result['family_size'],
                'certificate_tests': result['certificate_tests'],
                'alpha_per_candidate': result['alpha_per_candidate'], 'critical': result['critical'],
                'lambda': lam, 'estimate': result['estimate'][k], 'upper': result['upper'][k],
                'standard_error': result['standard_error'][k], 'radius': result['radius'][k],
                'candidate_mse_kwh2': candidate_mse, 'reference_mse_kwh2': reference_mse,
                'true_difference_kwh2': delta, 'confidence_event_contains_truth': bool(event_each[k]),
                'selected_bound_covers_difference': bool(result['upper'][k] >= delta-1e-12)})
        chosen_pred = plan.reference+result['candidate_lambda'][j]*plan.directions[:, j]
        issued = plan.reference+result['deployed_lambda']*plan.directions[:, j]
        chosen_mse = float(weights @ (chosen_pred-truth)**2)
        deployed_mse = float(weights @ (issued-truth)**2)
        chosen_delta = chosen_mse-reference_mse
        cert = {**meta, 'family_size': result['family_size'], 'alpha_family': plan.alpha_family,
                'certificate_tests': result['certificate_tests'],
                'alpha_per_candidate': result['alpha_per_candidate'], 'critical': result['critical'],
                'allocation': plan.allocation, 'plan_sha256': plan_hash,
                'certificate_scope': 'conditional_fixed_target_menu_known_gaussian',
                'selected_candidate': result['selected_name'], 'lambda': result['candidate_lambda'][j],
                'deployed_lambda': result['deployed_lambda'], 'accepted': result['accepted'],
                'estimate': result['estimate'][j], 'upper': result['upper'][j],
                'standard_error': result['standard_error'][j], 'radius': result['radius'][j],
                'reference_mse_kwh2': reference_mse, 'candidate_mse_kwh2': chosen_mse,
                'deployed_mse_kwh2': deployed_mse, 'true_candidate_difference_kwh2': chosen_delta,
                'true_deployed_difference_kwh2': deployed_mse-reference_mse,
                'upper_covers_selected_difference': bool(result['upper'][j] >= chosen_delta-1e-12),
                'family_confidence_event_contains_truth': bool(event_each.all()),
                'harmful_adoption': bool(result['accepted'] and chosen_delta > 0),
                'margin_failure_adoption': bool(result['accepted'] and chosen_delta >= -cfg['practical_mse_margin_kwh2'])}
        certificates.append(cert)
        for i, count in enumerate(plan.counts):
            menu_audit.append({**meta, 'audit_data_id': 'target_audit:'+meta['cell'], 'point_index': i,
                               'replications': int(count), 'weight': weights[i],
                               'reference_prediction': plan.reference[i], 'observed_mean': means[i],
                               'directions_json': json.dumps(plan.directions[i].tolist()),
                               'plan_sha256': plan_hash})
        deployed = core.deploy(reference, candidates, result, box)
        add_model({**meta, 'accepted': result['accepted'], 'selected_candidate': result['selected_name'],
                   'deployed_lambda': result['deployed_lambda']}, deployed)
    for (mechanism, cell), truth in audit_truths.items():
        matching = [p for m, _, _, p, _ in planned if m['mechanism'] == mechanism and m['cell'] == cell]
        for i in range(len(truth)):
            for j in range(max(int(p.counts[i]) for p in matching)):
                queries.append({'seed': seed, 'mechanism': mechanism, 'data_id': 'target_audit:'+cell,
                    'point_index': i, 'replication': j, 'observed_residual_kwh': truth[i]+audit_noise[i, j]})

    # PHASE 3: only after all deployed decisions, create independent evaluation.
    test = ref.make_bank(rng(cfg, seed, 40), cfg['test_pairs_per_cell'])
    test_banks = legacy.factorial_banks(test)
    deployment, finite_menu = [], []
    for meta, model in pending:
        mechanism, cell = meta['mechanism'], meta['cell']
        bank, degraded = test_banks[cell]
        reference = sources[mechanism]['gray4'] if meta['reference_method'] == 'source72_gray4' else frozen
        metrics = v5.evaluate(model, bank, cfg['mechanisms'][mechanism], degraded, ns)
        reference_metrics = v5.evaluate(reference, bank, cfg['mechanisms'][mechanism], degraded, ns)
        frozen_metrics = v5.evaluate(frozen, bank, cfg['mechanisms'][mechanism], degraded, ns)
        deployment.append({**meta, 'constrained': model.constrained, 'constraint_min_slack': model.min_slack,
            **metrics, 'evaluation_reference': meta['reference_method'] or 'frozen_base',
            'delta_reference_mse_kwh2': metrics['response_mse_kwh2']-reference_metrics['response_mse_kwh2'],
            'delta_reference_mae_kwh': metrics['response_mae_kwh']-reference_metrics['response_mae_kwh'],
            'delta_frozen_mse_kwh2': metrics['response_mse_kwh2']-frozen_metrics['response_mse_kwh2'],
            'delta_frozen_mae_kwh': metrics['response_mae_kwh']-frozen_metrics['response_mae_kwh']})
        menu, _ = audit_banks[cell]
        truth = audit_truths[(mechanism, cell)]
        pred, rp, fp = (v5.predict(m, menu, ns) for m in (model, reference, frozen))
        mse = float(weights @ (pred-truth)**2)
        finite_menu.append({**meta, 'evaluation_reference': meta['reference_method'] or 'frozen_base',
            'menu_mse_kwh2': mse, 'menu_mae_kwh': float(weights @ abs(pred-truth)),
            'reference_menu_mse_kwh2': float(weights @ (rp-truth)**2),
            'frozen_menu_mse_kwh2': float(weights @ (fp-truth)**2),
            'delta_reference_mse_kwh2': mse-float(weights @ (rp-truth)**2),
            'delta_frozen_mse_kwh2': mse-float(weights @ (fp-truth)**2)})
    bank_hashes.append({'seed': seed, 'data_id': 'independent_test', 'sha256': digest(bank_record(test))})
    return {'per_seed': deployment, 'finite_menu_per_seed': finite_menu,
            'certificate_per_seed': certificates, 'candidate_certificates': candidate_certificates,
            'menu_audit': menu_audit, 'query_ledger': queries, 'observation_costs': costs,
            'data_split_audit': provenance, 'bank_hashes': bank_hashes}, model_records


def paired_summary(a, b):
    if not a.index.equals(b.index): raise AssertionError('Unpaired seed rows')
    delta = (a-b).to_numpy(float); n = len(delta); mean = float(delta.mean())
    sd = float(delta.std(ddof=1)) if n > 1 else None
    if n > 1 and sd > 0:
        half = float(t.ppf(.975, n-1)*sd/np.sqrt(n))
        p = float(2*t.sf(abs(mean)/(sd/np.sqrt(n)), n-1))
    elif n > 1:
        half, p = 0., 1. if mean == 0 else 0.
    else: half, p = None, None
    wins, losses = int((delta < -1e-12).sum()), int((delta > 1e-12).sum())
    return {'n_seeds': n, 'candidate_mean': float(a.mean()), 'reference_mean': float(b.mean()),
            'mean_difference': mean, 'sd_difference': sd,
            'ci_low': mean-half if half is not None else None,
            'ci_high': mean+half if half is not None else None, 'p_t_two_sided': p,
            'p_sign_two_sided': float(binomtest(wins, wins+losses).pvalue) if wins+losses else 1.,
            'wins': wins, 'losses': losses, 'ties': n-wins-losses,
            'relative_change_percent': 100*(a.mean()/b.mean()-1) if b.mean() != 0 else None}


def summaries(cfg, tables):
    deployment, menus = tables['per_seed'], tables['finite_menu_per_seed']
    aggregate_rows, paired_rows = [], []
    sources = [('continuous', deployment, ['response_mae_kwh', 'response_mse_kwh2', 'trajectory_mae_kwh']),
               ('finite_menu', menus, ['menu_mse_kwh2', 'menu_mae_kwh'])]
    main_pairs = [(x['candidate'], x['reference']) for x in cfg['primary_contrasts']]
    extra_pairs = [('target72_gray4', 'pooled72_72_gray4'), ('target72_gray7', 'pooled72_72_gray7'),
                   ('target72_gray7', 'source144_gray7'), ('pooled72_72_gray4', 'source144_gray4'),
                   ('family4_fit36_audit36_frozenref', 'pooled72_72_gray7'),
                   ('family4_fit36_audit36_frozenref', 'target72_gray7'),
                   ('family4_fit36_audit36_frozenref', 'pooled72_36_targetaudit36_frozenref'),
                   ('target36_audit36_frozenref', 'target72_gray7'),
                   ('pooled72_36_targetaudit36_frozenref', 'pooled72_36_gray7_unchecked'),
                   ('target36_audit36_frozenref', 'target36_gray7_unchecked'),
                   ('target36_audit36_uniform', 'target36_audit36_frozenref'),
                   ('target36_audit36_uniform', 'family4_fit36_audit36_frozenref'),
                   ('target48_audit24_uniform', 'target36_audit36_frozenref'),
                   ('target60_audit12_uniform', 'target36_audit36_frozenref'),
                   ('target48_audit24_uniform', 'target48_gray7_unchecked'),
                   ('target60_audit12_uniform', 'target60_gray7_unchecked'),
                   ('target36_audit36_uniform', 'target72_gray7'),
                   ('target48_audit24_uniform', 'target72_gray7'),
                   ('target60_audit12_uniform', 'target72_gray7'),
                   ('common_k1_alpha4_uniform', 'common_k1_uniform'),
                   ('common_k2_alpha4_uniform', 'common_k2_uniform'),
                   ('common_k2_alpha4_uniform', 'common_k1_alpha4_uniform'),
                   ('common_k4_uniform', 'common_k1_alpha4_uniform'),
                   ('common_k4_uniform', 'common_k2_alpha4_uniform'),
                   ('common_k4_uniform', 'family4_fit36_audit36_frozenref')]
    for suite, df, metrics in sources:
        for (mechanism, cell, method), group in df.groupby(['mechanism', 'cell', 'method'], sort=True):
            for metric in metrics:
                s = group[metric]
                aggregate_rows.append({'suite': suite, 'mechanism': mechanism, 'cell': cell,
                    'method': method, 'metric': metric, 'mean': s.mean(), 'sd': s.std(ddof=1), 'n_seeds': len(s)})
        for (mechanism, cell), group in df.groupby(['mechanism', 'cell'], sort=True):
            pairs = set(main_pairs+extra_pairs)
            pairs.update((m, 'frozen_base') for m in group.method.unique() if m != 'frozen_base')
            for aname, bname in sorted(pairs):
                a = group[group.method == aname].set_index('seed').sort_index()
                b = group[group.method == bname].set_index('seed').sort_index()
                for metric in metrics:
                    paired_rows.append({'suite': suite, 'mechanism': mechanism, 'cell': cell,
                        'candidate': aname, 'reference': bname, 'metric': metric,
                        **paired_summary(a[metric], b[metric])})
    paired = pd.DataFrame(paired_rows)
    primary_rows, cell_rows = [], []
    expected_cells = len(cfg['mechanisms'])*len(cfg['cells'])
    macro_rows = []
    for (seed, method), group in deployment.groupby(['seed', 'method'], sort=True):
        if len(group) != expected_cells or group.duplicated(['mechanism', 'cell']).any():
            raise AssertionError('Balanced macro average requires every prespecified cell once')
        macro_rows.append({'seed': seed, 'method': method, 'n_cells': expected_cells,
            cfg['primary_performance_metric']: group[cfg['primary_performance_metric']].mean(),
            'mean_observed_pairs': group.n_observed_pairs.mean()})
    macro = pd.DataFrame(macro_rows)
    for contrast in cfg['primary_contrasts']:
        sel = paired[(paired.suite == 'continuous') & (paired.metric == cfg['primary_performance_metric']) &
                     (paired.candidate == contrast['candidate']) & (paired.reference == contrast['reference'])]
        cell_rows.extend([{**row, 'contrast_id': contrast['id'], 'primary': False,
            'interpretation': 'exploratory cellwise heterogeneity'} for row in sel.to_dict('records')])
        a = macro[macro.method == contrast['candidate']].set_index('seed').sort_index()
        b = macro[macro.method == contrast['reference']].set_index('seed').sort_index()
        result = paired_summary(a[cfg['primary_performance_metric']], b[cfg['primary_performance_metric']])
        primary_rows.append({'suite': 'continuous_macro', 'mechanism': 'equal_macro_three_mechanisms',
            'cell': 'equal_macro_four_cells', 'candidate': contrast['candidate'], 'reference': contrast['reference'],
            'metric': cfg['primary_performance_metric'], 'contrast_id': contrast['id'],
            'primary': True, 'n_cells_per_seed': expected_cells, **result,
            'candidate_observed_pairs': a.mean_observed_pairs.mean(),
            'reference_observed_pairs': b.mean_observed_pairs.mean(),
            'practical_mean_improvement': result['relative_change_percent'] <= -100*cfg['practical_mae_improvement_fraction']})
    primary = pd.DataFrame(primary_rows)
    if len(primary) != 4: raise AssertionError('Prespecified performance family is not complete')
    for source, target in [('p_t_two_sided', 'p_holm_4'), ('p_sign_two_sided', 'p_sign_holm_4')]:
        p = primary[source].to_numpy(float)
        adjusted = np.full(len(p), np.nan)
        if np.isfinite(p).all():
            order = np.argsort(p, kind='stable')
            adjusted[order] = np.minimum(1., np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
        primary[target] = adjusted
    primary['multiplicity_family_size'] = 4
    return pd.DataFrame(aggregate_rows), paired, primary, pd.DataFrame(cell_rows), macro


def verify(cfg, tables):
    d, c, menu, costs, provenance = (tables[k] for k in ('per_seed', 'certificate_per_seed',
        'finite_menu_per_seed', 'observation_costs', 'data_split_audit'))
    for name in ('per_seed', 'finite_menu_per_seed', 'certificate_per_seed', 'data_split_audit'):
        if tables[name].duplicated(GRAIN).any(): raise AssertionError('Duplicate grain in '+name)
    for df in (d, c, menu):
        if not (df.n_source_fit_pairs+df.n_target_fit_pairs+df.n_target_audit_pairs == df.n_observed_pairs).all():
            raise AssertionError('Observation cost mismatch')
        if not (df.n_observed_pairs+df.unused_pair_budget == 144).all(): raise AssertionError('Budget mismatch')
        if not (df.n_physical_rollouts == 2*df.n_observed_pairs).all(): raise AssertionError('Rollout cost mismatch')
        if (df.n_target_observed_pairs > 72).any(): raise AssertionError('Target budget overflow')
    summed = costs.groupby(GRAIN).stage_pairs.sum()
    expected = d.set_index(GRAIN).n_observed_pairs
    pd.testing.assert_series_equal(summed.sort_index(), expected.sort_index(), check_names=False)
    constrained = d[d.constrained]
    if constrained.increment_violation_rate.max() > 0 or constrained.operating_violation_rate.max() > 0:
        raise AssertionError('Constrained model violates declared experiment paths')
    if d.anchor_max_change_kwh.max() > 1e-10: raise AssertionError('Immutable anchor changed')
    if not provenance.fit_audit_data_ids_disjoint.all(): raise AssertionError('Audit leakage')
    joined = c.merge(menu, on=GRAIN, suffixes=('_cert', '_menu'), validate='one_to_one')
    if abs(joined.deployed_mse_kwh2-joined.menu_mse_kwh2).max() > 1e-12:
        raise AssertionError('Certificate and finite-menu deployment disagree')
    rejected = c[(~c.accepted) & (c.reference_method == 'frozen_base')]
    if rejected.deployed_lambda.abs().max() > 0: raise AssertionError('Rejected repair was deployed')
    if (c.family_confidence_event_contains_truth & c.margin_failure_adoption).any():
        raise AssertionError('Claimed simultaneous event failed to control selected risk')
    if (c.certificate_tests < c.family_size).any():
        raise AssertionError('Candidate multiplicity denominator is too small')
    if not np.allclose(c.alpha_per_candidate, c.alpha_family/c.certificate_tests, rtol=0, atol=1e-16):
        raise AssertionError('Candidate alpha accounting mismatch')
    audit = tables['menu_audit']
    matched = ['common_k1_uniform', 'common_k2_uniform', 'common_k4_uniform',
               'common_k1_alpha4_uniform', 'common_k2_alpha4_uniform']
    for (seed, mechanism, cell), group in audit[audit.method.isin(matched)].groupby(['seed', 'mechanism', 'cell']):
        baseline = group[group.method == 'common_k1_uniform'].sort_values('point_index')
        for method in matched:
            arm = group[group.method == method].sort_values('point_index')
            if not np.array_equal(arm.replications.to_numpy(), baseline.replications.to_numpy()):
                raise AssertionError('Candidate-count diagnostic has unmatched allocation')
            if not np.array_equal(arm.observed_mean.to_numpy(), baseline.observed_mean.to_numpy()):
                raise AssertionError('Candidate-count diagnostic has unmatched observations')
            for x, y in zip(arm.directions_json, baseline.directions_json):
                if json.loads(x)[0] != json.loads(y)[0]:
                    raise AssertionError('Candidate-count diagnostic changed its first candidate')
    for fit, audit_n in cfg['fit_audit_frontier']:
        name = f'target{fit}_audit{audit_n}_uniform'
        a = audit[audit.method == name]
        if not (a.replications == audit_n//cfg['audit_menu_size']).all():
            raise AssertionError('Uniform frontier allocation changed')
        if not (d[d.method == name].n_observed_pairs == 72).all():
            raise AssertionError('Target frontier charged wrong physical cost')
    for metric in ('response_mae_kwh', 'response_mse_kwh2'):
        a = d[d.method == 'target36_audit36_uniform'].set_index(['seed', 'mechanism', 'cell'])[metric].sort_index()
        b = d[d.method == 'common_k1_uniform'].set_index(['seed', 'mechanism', 'cell'])[metric].sort_index()
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())
    unused = d[d.diagnostic_unused_source]
    if not (unused.n_source_fit_pairs == 72).all():
        raise AssertionError('Unconsumed diagnostic source acquisitions were hidden')
    return {'budget_accounting_passed': True, 'fit_audit_disjoint': True,
            'all_decisions_precede_test_generation': True, 'constrained_violations': 0,
            'maximum_anchor_change_kwh': float(d.anchor_max_change_kwh.max()),
            'all_claimed_family_events_control_selected_practical_risk': True,
            'common_candidate_families_have_identical_audit_observations': True,
            'frontier_uniform_replicates': [3, 2, 1],
            'diagnostic_unused_source_cost_visible': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    if not output.is_absolute(): raise ValueError('--output must be absolute')
    if output.exists(): raise FileExistsError('Refusing to overwrite '+str(output))
    if HERE not in output.parents: raise ValueError('Output must stay inside v8/physical')
    cfg = json.loads((HERE/'protocol.json').read_text())
    lock = None if args.debug else validate_lock()
    started = time.perf_counter()
    collections, models = {}, []
    seeds = cfg['debug_seeds'] if args.debug else cfg['seeds']
    for i, seed in enumerate(seeds):
        returned, fitted = run_seed(cfg, seed)
        for name, rows in returned.items(): collections.setdefault(name, []).extend(rows)
        models.extend(fitted)
        print(json.dumps({'seed_complete': seed, 'done': i+1, 'total': len(seeds)}), flush=True)
    tables = {name: pd.DataFrame(rows) for name, rows in collections.items()}
    diagnostics = verify(cfg, tables)
    (tables['aggregate'], tables['paired'], tables['primary_comparisons'],
     tables['cellwise_primary_contrasts'], tables['macro_per_seed']) = summaries(cfg, tables)
    if not args.debug: validate_lock()
    output.mkdir(parents=True)
    hashes = {}
    for name, table in sorted(tables.items()):
        path = output/(name+'.csv')
        table.to_csv(path, index=False, float_format='%.17g')
        hashes[path.name] = sha(path)
    (output/'models.json').write_text(json.dumps(clean(models), sort_keys=True)+'\n')
    c = tables['certificate_per_seed']; d = tables['per_seed']
    accepted = d[d.method.isin(cfg['audit_methods']) & d.accepted.eq(True)]
    summary = {'version': cfg['version'], 'debug': args.debug, 'seeds': seeds,
        'elapsed_seconds': time.perf_counter()-started, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'runtime_versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'pandas': pd.__version__, 'scipy': scipy.__version__},
        'protocol_sha256': sha(HERE/'protocol.json'), 'lock_sha256': sha(HERE/'protocol_lock.json') if lock else None,
        'row_counts': {name: len(table) for name, table in tables.items()},
        'primary_family_size': 4,
        'audit_adoptions': int(c.accepted.sum()), 'fixed_menu_harmful_adoptions': int(c.harmful_adoption.sum()),
        'fixed_menu_margin_failures': int(c.margin_failure_adoption.sum()),
        'accepted_continuous_mse_worse_than_own_reference': int((accepted.delta_reference_mse_kwh2 > 1e-12).sum()),
        'accepted_continuous_mae_worse_than_own_reference': int((accepted.delta_reference_mae_kwh > 1e-12).sum()),
        'csv_sha256': hashes, 'diagnostics': diagnostics}
    (output/'summary.json').write_text(json.dumps(clean(summary), indent=2)+'\n')
    print(json.dumps(clean(summary)), flush=True)


if __name__ == '__main__': main()
