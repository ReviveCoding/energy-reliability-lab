"""Coherent update/value contraction, prospective pilot screen, optional oracles.

All prior versions are imported read-only. Deployable routines accept only explicit
observations and metadata. Privileged laws enter a separate evaluation block after
deployable parameter freeze. Public-seeded synthetic outputs are not DP releases.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location('deviceguard_v7_readonly', PROJECT/'v7/deviceguard/methods.py')
v7 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v7
_spec.loader.exec_module(v7)
v6, v5, v4 = v7.v6, v7.v5, v7.v4
digest_arrays = v7.digest_arrays
observable_metadata = v7.observable_metadata
collect_pilot = v7.collect_pilot
fit_correction = v7.fit_correction
correction_inputs = v7.correction_inputs
ridge_prior = v7.ridge_prior


def generated(seed, tag, n, family, private, test, c, response):
    data = v7.generated(seed, tag, n, family, private, test, c, response)
    data.ids = [x.replace('v7_', 'v8_') for x in data.ids]
    return data


def normalized_moments(rows, source, state, ridge):
    selected = [r for r in rows if r['source'] == source and r['state'] == state]
    score = np.array([r['base_score'] for r in selected])
    delta = np.array([r['fitted_delta'] for r in selected])
    residual = np.array([r['residual'] for r in selected])
    denominator = float(score@score + len(score)*ridge)
    a = float(score@(residual*delta)/denominator)
    b = float(score@(delta*delta)/denominator)
    assert b >= 0
    return a, b, len(selected)


def fit_coherent(rows, c):
    """Six contraction coefficients fixed on fit; independent audit values.

    The baseline-update algebra is E[loss gain] = 2*q*E[r*d]-q^2*E[d^2].
    Proportionality to the fitted score is an explicit working-model restriction.
    No lower confidence bound or post-pilot shift guarantee is asserted.
    """
    cfg = c['study']
    fit = [r for r in rows if r['phase'] == 'fit']
    audit = [r for r in rows if r['phase'] == 'audit']
    q = np.zeros((2, 3)); a = q.copy(); b = q.copy(); diagnostics = []
    for source in range(2):
        for state in range(3):
            af, bf, nf = normalized_moments(fit, source, state, cfg['value_ridge'])
            aa, ba, na = normalized_moments(audit, source, state, cfg['value_ridge'])
            q[source, state] = np.clip(af/(bf+cfg['coherent_q_ridge']), *cfg['coherent_q_bounds'])
            a[source, state], b[source, state] = aa, ba
            gain = 2*q[source, state]*aa-q[source, state]**2*ba
            diagnostics.append(dict(source=source, state=state, fit_queries=nf, audit_queries=na,
                fit_a=af, fit_b=bf, audit_a=aa, audit_b=ba, q=q[source, state], gain_scale=gain))
    model = dict(q=q, a=a, b=b)
    model['digest'] = digest_arrays(q, a, b)
    return model, diagnostics


def coherent_inputs(meta, model):
    q = model['q'][:, meta['state']]
    a = model['a'][:, meta['state']]*meta['base_score']
    b = model['b'][:, meta['state']]*meta['base_score']
    return q, 2*q*a-q*q*b


def pilot_worst_case_cost(c):
    cfg = c['study']; n = cfg['pilot_fit_households']+cfg['pilot_audit_households']
    # One reading in each of 3 states x 4 calendar quadrants x 2 sources.
    queries = n*3*4*len(c['acquisition']['sources'])
    query_cost = n*3*4*sum(x['cost'] for x in c['acquisition']['sources'])
    return float(query_cost+queries*cfg['target_label_cost'])


def pilot_screen(public_meta, c, budget_per_case, price, decision_cases):
    """Pre-pilot screen using source metadata only, not a true gain bound."""
    assert public_meta['base_score'].shape[1] == decision_cases
    worst = pilot_worst_case_cost(c)
    cap = int(np.floor(budget_per_case*decision_cases))
    costs = np.array([s['cost'] for s in c['acquisition']['sources']])
    choice = v6.actions(public_meta['base_score'], public_meta, costs, cap, price, worst, 'total_cap')
    if choice is None:
        return dict(screen_pass=False, worst_case_pilot_cost=worst, source_modeled_gain=0.,
            source_modeled_deployment_cost=0., source_modeled_net_gain=-float('inf'),
            source_metadata_sha256=digest_arrays(public_meta['base_score'], public_meta['eligible']))
    pos = np.flatnonzero(choice >= 0)
    cost = float(costs[choice[pos]].sum())
    gain = float(public_meta['base_score'][choice[pos], pos].sum())
    net = (gain-price*(cost+worst))/decision_cases
    return dict(screen_pass=bool(net > 0), worst_case_pilot_cost=worst,
        source_modeled_gain=gain/decision_cases, source_modeled_deployment_cost=cost,
        source_modeled_net_gain=net,
        source_metadata_sha256=digest_arrays(public_meta['base_score'], public_meta['eligible']))


def prediction_delta(meta, readings, source, positions, kind, c, model=None, true_queries=None,
                     coherent_model=None, true_beta=None):
    p = np.asarray(positions, int)
    if kind in ('fitted', 'corrected', 'oracle_true_centered'):
        return v7.prediction_delta(meta, readings, source, p, kind, c, model, true_queries)
    fitted = v7.prediction_delta(meta, readings, source, p, 'fitted', c)
    if kind == 'zero':
        return np.zeros_like(fitted)
    if kind == 'coherent':
        return coherent_model['q'][source, meta['state'][p]]*fitted
    if kind == 'mean_only':
        z = readings[source].ravel()[p]
        mean_adjustment = meta['channel_x'][p]@model['channel']
        return meta['sensitivity'][p]*meta['query_gain'][source, p]*(z-meta['query_mean'][source, p]-mean_adjustment)
    if kind == 'multiplier_only':
        multiplier = np.clip(meta['multiplier_x'][p]@model['multiplier'],
            -c['study']['multiplier_clip'], c['study']['multiplier_clip'])
        return fitted*multiplier
    if kind == 'oracle_true_response':
        query = true_queries[source]
        return true_beta.ravel()[p]*query[2].ravel()[p]*(readings[source].ravel()[p]-query[1].ravel()[p])
    raise ValueError(kind)


def evaluate(base, y, meta, qd, choice, c, kind, model=None, true_queries=None,
             coherent_model=None, true_beta=None, trace_count=0):
    pred = base.copy().ravel()
    costs = np.array([s['cost'] for s in c['acquisition']['sources']])
    for source in range(2):
        pos = np.flatnonzero(choice == source)
        pred[pos] += prediction_delta(meta, qd['readings'], source, pos, kind, c, model,
            true_queries, coherent_model, true_beta)
    sq = (pred.reshape(base.shape)-y[None])**2
    household = sq.mean(axis=(2, 3)); state = household.mean(axis=1)
    positions = np.flatnonzero(choice >= 0)
    actual = float(costs[choice[positions]].sum())
    late = int(np.sum(qd['arrival'][choice[positions], positions] > qd['deadline'][positions]))
    assert late == 0
    metrics = dict(mse_mean=float(state.mean()), mse_worst=float(state.max()),
        mse_normal=float(state[0]), mse_stale=float(state[1]), mse_missing=float(state[2]),
        household_p95_worst=float(np.quantile(household.max(axis=0), .95)),
        actual_deployment_cost=actual, purchases=len(positions),
        fast_purchases=int(np.sum(choice == 0)), slow_purchases=int(np.sum(choice == 1)),
        late_purchases=late, choice_sha256=digest_arrays(choice))
    traces = []
    if len(positions) and trace_count:
        selected = positions[np.linspace(0, len(positions)-1, min(trace_count, len(positions)), dtype=int)]
        for pos in selected:
            source = int(choice[pos]); idx = np.unravel_index(int(pos), base.shape)
            delta = float(pred[pos]-base.ravel()[pos]); residual = float(y[idx[1:]]-base[idx])
            traces.append(dict(position=int(pos), source=source, state=idx[0], household_index=idx[1],
                window=idx[2], case=idx[3], baseline=float(base[idx]), target=float(y[idx[1:]]),
                delta=delta, actual_gain=float(2*residual*delta-delta*delta),
                reading=float(qd['readings'][source].ravel()[pos]), cost=float(costs[source]),
                arrival_time=float(qd['arrival'][source, pos]), deadline=float(qd['deadline'][pos])))
    return metrics, traces


def study_seed(seed, c):
    cfg = c['study']
    names = ['per_seed', 'oracle_per_seed', 'ablation_per_seed', 'pilot_queries', 'pilot_costs',
             'calibration', 'coherent_moments', 'parameters', 'audits', 'query_trace', 'pilot_screen']
    out = {name: [] for name in names}
    costs = np.array([s['cost'] for s in c['acquisition']['sources']])
    pilot_n = cfg['pilot_fit_households']+cfg['pilot_audit_households']
    nominal_epsilon = v6.train_privacy(c)['training_recipe_epsilon']
    decision_cases = 3*cfg['test_households']*c['windows_per_household']*c['cases_per_window']
    for ci, (condition, scenario) in enumerate(cfg['scenarios'].items()):
        for ri, (response_name, response) in enumerate(cfg['response_types'].items()):
            common = dict(seed=seed, condition=condition, response_type=response_name)
            tag = 8000000+ci*100000+ri*10000
            ch, trans, start, public, pubids = v5.public_model(seed, tag, scenario['source_family'], c, response['interaction'])
            train = generated(seed, tag+10, cfg['fit_households'], scenario['fit_family'], True, False, c, response)
            x, y = v5.transformed(train, ch, trans)
            w, fitdiag = v5.fit_dp(seed, tag+20, x, y, start, 'full', cfg['state_weights'], c, cfg['fit_households'])
            # Pre-pilot decision receives no pilot data and no test cohort.
            qpublic = v5.query_data(seed, tag+25, public, ch, c)
            public_meta = observable_metadata(public, ch, w, trans, qpublic, c)
            screens = {}
            for budget in cfg['budget_units_per_case']:
                for price in cfg['prices_per_unit']:
                    screen = pilot_screen(public_meta, c, budget, price, decision_cases)
                    screens[budget, price] = screen
                    out['pilot_screen'].append(common | dict(budget_per_case=budget, price=price) | screen)
            # Research runs all branch counterfactuals; a rejecting screened policy
            # is charged no pilot and never consults its realized fitted model.
            pilot = generated(seed, tag+11, pilot_n, scenario['sentinel_family'], True, True, c, response)
            qp = v5.query_data(seed, tag+21, pilot, ch, c)
            plan = v6.sentinel_plan(seed, tag+31, pilot, qp, c)
            observed, receipt = collect_pilot(pilot, ch, w, trans, qp, plan, c)
            assert receipt['total_upfront_cost'] <= pilot_worst_case_cost(c)
            model, calibration = fit_correction(observed, c)
            coherent, moment_diag = fit_coherent(observed, c)
            frozen_digest = model['digest']; coherent_digest = coherent['digest']
            out['pilot_queries'].extend(common | r for r in observed)
            out['pilot_costs'].append(common | receipt | dict(model_digest=frozen_digest,
                coherent_digest=coherent_digest, worst_case_cost=pilot_worst_case_cost(c)))
            out['calibration'].extend(common | r for r in calibration)
            out['coherent_moments'].extend(common | r for r in moment_diag)
            for label, obj, components in [('v7', model, ['channel', 'multiplier', 'gain_scale']),
                                           ('v8', coherent, ['q', 'a', 'b'])]:
                for component in components:
                    for j, value in enumerate(obj[component].ravel()):
                        out['parameters'].append(common | dict(model=label, component=component, index=j, value=float(value)))
            test = generated(seed, tag+12, cfg['test_households'], scenario['test_family'], True, True, c, response)
            qt = v5.query_data(seed, tag+22, test, ch, c)
            meta = observable_metadata(test, ch, w, trans, qt, c)
            _, base, y = v6.baseline_prediction(test, ch, w, trans)
            _, _, oldscore = correction_inputs(meta, model, c)
            _, coherent_score = coherent_inputs(meta, coherent)
            n = base.size; assert n == decision_cases
            for budget in cfg['budget_units_per_case']:
                cap = int(np.floor(budget*n))
                for price in cfg['prices_per_unit']:
                    for policy in cfg['deploy_policies']:
                        paid = policy in ('structured_residual', 'coherent_contraction') or (
                            policy == 'screened_coherent' and screens[budget, price]['screen_pass'])
                        upfront = receipt['total_upfront_cost'] if paid else 0.
                        kind = 'fitted'
                        if policy == 'none' or (policy == 'screened_coherent' and not paid):
                            choice = np.full(n, -1, int)
                        else:
                            if policy == 'structured_residual':
                                score, kind = oldscore, 'corrected'
                            elif policy in ('coherent_contraction', 'screened_coherent'):
                                score, kind = coherent_score, 'coherent'
                            else:
                                score = meta['base_score']
                            choice = v6.actions(score, meta, costs, cap, price, upfront, 'total_cap')
                        assert choice is not None
                        primary_grid = budget == .5 and price == .02
                        met, trace = evaluate(base, y, meta, qt, choice, c, kind, model,
                            coherent_model=coherent, trace_count=cfg['trace_rows_per_policy'] if primary_grid else 0)
                        total = met['actual_deployment_cost']+upfront
                        assert total <= cap+1e-9
                        label = common | dict(budget_per_case=budget, price=price, policy=policy)
                        out['per_seed'].append(label | dict(policy_role=cfg['policy_roles'][policy]) | met |
                            dict(decision_cases=n, common_cap=cap, upfront_query_cost=receipt['query_cost'] if paid else 0.,
                                upfront_label_cost=receipt['label_cost'] if paid else 0., upfront_total_cost=upfront,
                                total_actual_cost=total, total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                                pilot_purchased=paid, nominal_training_epsilon=nominal_epsilon, target_pilot_is_dp=False,
                                model_digest=(coherent_digest if kind == 'coherent' else frozen_digest) if paid else '',
                                update_kind=kind))
                        out['query_trace'].extend(label | dict(experiment='deployment', updater=kind) | r for r in trace)
                    if budget == .5 and price == .02:
                        choice = v6.actions(meta['base_score'], meta, costs, cap, price,
                            receipt['total_upfront_cost'], 'total_cap')
                        choice_hash = digest_arrays(choice)
                        for updater in cfg['ablation_updaters']:
                            met, trace = evaluate(base, y, meta, qt, choice, c, updater, model,
                                coherent_model=coherent, trace_count=cfg['trace_rows_per_policy'])
                            assert met['choice_sha256'] == choice_hash
                            total = met['actual_deployment_cost']+receipt['total_upfront_cost']
                            label = common | dict(budget_per_case=budget, price=price, updater=updater)
                            out['ablation_per_seed'].append(label | met | dict(decision_cases=n, common_cap=cap,
                                total_actual_cost=total, total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                                updater_diagnostic_only=True))
                            out['query_trace'].extend(label | dict(policy='same_paid_fitted_mask', experiment='ablation') | r for r in trace)
            # Privileged laws are isolated after all deployable choices/parameters.
            oracle, tq = v6.oracle_scores(test, ch, w, trans, qt,
                v6.true_channel(scenario['test_family'], c), c, response)
            true_beta = v6.true_response(test, trans, c, response)
            for budget in cfg['budget_units_per_case']:
                cap = int(np.floor(budget*n))
                for price in cfg['prices_per_unit']:
                    for policy in cfg['oracle_policies']:
                        response_oracle = policy == 'oracle_optional_true_response'
                        scores = oracle['rank_true_response_true_channel' if response_oracle else 'oracle_signed_true_innovation']
                        kind = 'oracle_true_response' if response_oracle else 'oracle_true_centered'
                        choice = v6.actions(scores, meta, costs, cap, price, 0., 'total_cap')
                        pos = np.flatnonzero(choice >= 0)
                        expected = float(scores[choice[pos], pos].sum())/n
                        met, trace = evaluate(base, y, meta, qt, choice, c, kind,
                            true_queries=tq, true_beta=true_beta,
                            trace_count=cfg['trace_rows_per_policy'] if budget == .5 and price == .02 else 0)
                        total = met['actual_deployment_cost']
                        assert expected-price*total/n >= -1e-12
                        label = common | dict(budget_per_case=budget, price=price, policy=policy)
                        out['oracle_per_seed'].append(label | met | dict(decision_cases=n, common_cap=cap,
                            total_actual_cost=total, upfront_total_cost=0., total_objective_mse_plus_price=met['mse_mean']+price*total/n,
                            expected_gross_gain=expected, expected_net_gain=expected-price*total/n,
                            privileged_law_only=True, realized_oracle_targets_used=False, update_kind=kind))
                        out['query_trace'].extend(label | dict(experiment='oracle', updater=kind) | r for r in trace)
            allids = pubids+train.ids+pilot.ids+test.ids
            assert len(allids) == len(set(allids))
            assert frozen_digest == digest_arrays(model['channel'], model['multiplier'], model['gain_scale'])
            assert coherent_digest == digest_arrays(coherent['q'], coherent['a'], coherent['b'])
            out['audits'].append(common | dict(split_ids_disjoint=True, pilot_fit_audit_disjoint=True,
                source_screen_before_pilot=True, screen_never_reads_pilot_or_test=True,
                test_generated_after_model_freeze=True, model_unchanged_on_test=True,
                train_households=len(train.ids), pilot_fit_households=cfg['pilot_fit_households'],
                pilot_audit_households=cfg['pilot_audit_households'], test_households=len(test.ids),
                source_family=scenario['source_family'], fit_family=scenario['fit_family'],
                pilot_family=scenario['sentinel_family'], test_family=scenario['test_family'],
                null_target_weather=response['null_target_weather'], target_pilot_is_dp=False,
                training_clipping_rate=fitdiag['clipping_rate'], model_digest=frozen_digest,
                coherent_digest=coherent_digest))
    return out
