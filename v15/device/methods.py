"""Paid monitor-to-policy value for the frozen DeviceGuard acquisition problem.

Only the simulator boundary reads purchased payloads. The decision function
receives observable metadata and strictly matured paid gains. The Gaussian
posterior is a working decision model, not a frequentist risk certificate.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import copy
import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('device_frozen_v12_for_v14', ROOT / 'baseline/v12/deviceguard/methods.py')
v12 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v12
spec.loader.exec_module(v12)
v11, v10, v8, v6, v5 = v12.v11, v12.v10, v12.v8, v12.v6, v12.v5


class GainPosterior:
    """One Gaussian source-score gain ratio per observable channel state."""
    def __init__(self, audit_rows, rate):
        self.rate = float(rate)
        self.state = {}
        for state in (1, 2):
            groups = {}
            for row in audit_rows:
                if row['state'] == state:
                    groups.setdefault(row['household_id'], []).append(row)
            values = []
            for rows in groups.values():
                den = sum(max(float(r['base_score']), 0.) for r in rows)
                if den > 1e-9:
                    values.append(sum(float(r['fitted_actual_gain']) for r in rows) / den)
            noise = max(float(np.var(values, ddof=1)) if len(values) > 1 else 1., 1e-4)
            precision = 1. + len(values) / noise
            mean = (1. + sum(values) / noise) / precision
            self.state[state] = dict(mean=mean, variance=1. / precision,
                                     noise=noise, mature_rows=0, households=set())

    def advance(self, delta):
        for item in self.state.values():
            item['variance'] += max(float(delta), 0.) * self.rate * item['noise']

    def update(self, ready):
        # A household's simultaneous observations form one posterior update.
        groups = {}
        for row in ready:
            groups.setdefault((row['state'], row['household_id']), []).append(row)
        for (state, household), rows in sorted(groups.items()):
            item = self.state[state]
            den = sum(max(float(r['base_score']), 0.) for r in rows)
            if den <= 1e-9:
                continue
            observation = sum(float(r['fitted_actual_gain']) for r in rows) / den
            gain = item['variance'] / (item['variance'] + item['noise'])
            item['mean'] += gain * (observation - item['mean'])
            item['variance'] *= 1. - gain
            item['mature_rows'] += len(rows)
            item['households'].add(household)

    def supported(self, state, rows=16, households=8):
        item = self.state[state]
        return item['mature_rows'] >= rows and len(item['households']) >= households


def monitor_value(mean, variance, noise, batch, threshold, future_score_sum, price):
    """Normal EVSI decomposed into crossing probability and crossing value.

    The distribution is over the posterior mean after the proposed observations,
    not the latent outcome itself. All arguments are available at decision time.
    """
    if batch <= 0 or future_score_sum <= 0 or variance <= 0:
        return dict(gate_flip_probability=0., conditional_future_gain=0.,
                    gross_monitor_value=0., monitor_cost=3. * price * batch,
                    net_monitor_value=-3. * price * batch)
    future_mean_sd = math.sqrt(variance * variance / (variance + noise / batch))
    margin = abs(mean - threshold)
    z = margin / max(future_mean_sd, 1e-15)
    probability = float(ndtr(-z))
    density = math.exp(-.5 * z * z) / math.sqrt(2. * math.pi)
    improvement = max(future_mean_sd * density - margin * probability, 0.)
    gross = float(future_score_sum * improvement)
    conditional = gross / probability if probability > 1e-300 else 0.
    cost = 3. * price * batch
    return dict(gate_flip_probability=probability, conditional_future_gain=conditional,
                gross_monitor_value=gross, monitor_cost=cost, net_monitor_value=gross-cost)


def _empty_monitor():
    return dict(monitor_extra_query_cost=0., monitor_label_cost=0., monitor_requested=0,
                monitor_labels=0, monitor_rows_used=0, monitor_pending=0,
                monitor_query_overlap=0, monitor_planned=0, monitor_useless_horizon=0,
                supported_decision_points=0, decision_points=0, gate_flips=0,
                suspension_decisions=0, revalidation_decisions=0)


def mpv_policy(meta, qd, base, target, audit_rows, receipt, evidence, c, budget,
               price, variant='safe', rate=.01, min_rows=16, min_households=8):
    """Run a causal policy. Future/unused payloads never enter this function's gates."""
    if variant not in ('point', 'lower', 'safe', 'boundary_reimplementation'):
        raise ValueError(variant)
    config = v12.learner_config(c)
    n = len(meta['state'])
    cap = int(np.floor(budget * n))
    choices = np.full(n, -1, dtype=int)
    reference_choices = np.full(n, -1, dtype=int)
    offset = receipt['deployment_launch_clock']
    ticks, plans, last_use = v12.monitor_schedule(meta, qd, evidence, c, price, True)
    remaining_queries = sum(map(len, plans))
    maximum_queries = remaining_queries
    monitor = v12.MaturedMonitor(meta, qd, base, target, c, offset)
    posterior = GainPosterior(audit_rows, rate)
    model = v11.fit_gain(audit_rows, config)
    traces, value_rows, updates = [], [], []
    spent = 0.
    last_tick = float(ticks[0])
    support_points = decision_points = gate_flips = suspensions = revalidations = 0
    for tick, baseline_picks in zip(ticks, plans):
        clock = offset + float(tick)
        posterior.advance(float(tick)-last_tick)
        last_tick = float(tick)
        ready = monitor.settle(clock)
        posterior.update(ready)
        if ready and len(monitor.rows) >= c['v11']['monitor_min_mature_rows']:
            fade = float(np.exp(-len(monitor.rows)/c['v11']['monitor_initial_weight_decay']))
            model = v11.fit_gain(audit_rows+monitor.rows, config,
                                extra_weights=[fade]*len(audit_rows)+[1.]*len(monitor.rows))
            updates.append(dict(clock=clock, mature_rows=len(monitor.rows), initial_weight=fade,
                                latest_label=max(r['label_arrival_clock'] for r in monitor.rows),
                                model_sha256=v11.score_digest(model)))
        reference_scores = v11.predict_gain(meta, model, 0.)[0]
        reference_gate = reference_scores > price
        allowed = v12.frozen_eligibility(meta, evidence, price)
        policy_gate = reference_gate.copy()
        picks = []
        now = np.flatnonzero(qd['cutoff'] == tick)
        for state in (1, 2):
            state_now = now[(meta['state'][now] == state) & allowed['eligible'][0, now]]
            state_picks = [p for p in baseline_picks if meta['state'][p] == state]
            item = posterior.state[state]
            supported = posterior.supported(state, min_rows, min_households)
            decision_points += bool(len(state_now))
            support_points += bool(len(state_now) and supported)
            state_all = (meta['state'] == state) & allowed['eligible'][0]
            mean_gain = item['mean'] * meta['base_score'][0]
            lower_gain = (item['mean']-1.645*math.sqrt(item['variance'])) * meta['base_score'][0]
            upper_gain = (item['mean']+1.645*math.sqrt(item['variance'])) * meta['base_score'][0]
            if variant == 'point':
                policy_gate[state_all] = mean_gain[state_all] > price
            elif variant == 'lower':
                policy_gate[state_all] = lower_gain[state_all] > price
            elif variant == 'safe' and supported:
                suspend = state_all & reference_gate & (upper_gain < price)
                revalidate = state_all & ~reference_gate & (lower_gain > price)
                policy_gate[suspend] = False
                policy_gate[revalidate] = True
                suspensions += int(np.sum(suspend[now]))
                revalidations += int(np.sum(revalidate[now]))
            maturity = (float(qd['target'][state_picks[0]]) + c['v10']['label_extra_delay']) if state_picks else np.inf
            future = state_all & (qd['cutoff'] > maturity)
            future_scores = meta['base_score'][0, future]
            threshold = price / max(float(future_scores.mean()), 1e-9) if len(future_scores) else 0.
            value = monitor_value(item['mean'], item['variance'], item['noise'],
                                  len(state_picks), threshold, float(future_scores.sum()), price)
            if variant == 'safe' and not supported:
                selected = state_picks
                action = 'fallback'
            elif variant == 'boundary_reimplementation':
                # This independently defined comparator is not exact v13 code.
                lower = v11.predict_gain(meta, model, 1.)[0]
                se = np.zeros_like(reference_scores)
                finite = np.isfinite(reference_scores) & np.isfinite(lower)
                se[finite] = np.maximum(reference_scores[finite]-lower[finite], 0.)
                selected = [p for p in state_picks if abs(reference_scores[p]-price) <= se[p]
                            and value['net_monitor_value'] > 0.]
                action = 'monitor' if selected else 'keep'
            else:
                selected = state_picks if value['net_monitor_value'] > 0. else []
                action = 'monitor' if selected else ('suspend' if len(state_now) and not policy_gate[state_now].any() else 'keep')
            picks.extend(selected)
            value_rows.append(dict(tick=float(tick), clock=clock, state=state,
                                   posterior_mean=item['mean'], posterior_variance=item['variance'],
                                   mature_rows=item['mature_rows'], mature_households=len(item['households']),
                                   supported=supported, proposed_monitor_count=len(state_picks),
                                   selected_monitor_count=len(selected), future_cases=int(future.sum()),
                                   action=action, **value))
        gate_flips += int(np.sum(policy_gate[now] != reference_gate[now]))
        allowed['eligible'][0] &= policy_gate
        allowed['eligible'][:, qd['cutoff'] < tick] = False
        # Reserve the same still-possible future requests until their tick passes.
        upfront = receipt['total_upfront_cost'] + spent + monitor.query_extra + monitor.label_cost + 3.*remaining_queries
        reference_allowed = v12.frozen_eligibility(meta, evidence, price)
        reference_allowed['eligible'][0] &= reference_gate
        reference_allowed['eligible'][:, qd['cutoff'] < tick] = False
        reference_remaining = v10.fast_actions(meta['base_score'], reference_allowed, cap, price, upfront)
        if reference_remaining is not None:
            reference_choices[now] = reference_remaining[now]
        remaining = v10.fast_actions(meta['base_score'], allowed, cap, price, upfront)
        if remaining is None:
            remaining = np.full(n, -1, dtype=int)
        choices[now] = remaining[now]
        spent += int(np.sum(choices[now] == 0))
        monitor.request(picks, choices, clock)
        remaining_queries -= len(baseline_picks)
        assert receipt['total_upfront_cost']+spent+monitor.query_extra+monitor.label_cost <= cap+1e-9
        traces.append(dict(tick=float(tick), clock=clock, monitor_queries=len(picks),
                           matured_rows_used=len(monitor.rows), deployment_queries=int(np.sum(choices[now] == 0)),
                           cumulative_deployment_cost=spent,
                           cumulative_monitor_extra=monitor.query_extra+monitor.label_cost,
                           remaining_planned_queries=remaining_queries,
                           reserved_future_cost=3.*remaining_queries,
                           model_sha256=v11.score_digest(model)))
    rows = monitor.rows + monitor.pending
    for row in rows:
        row['last_eligible_decision_clock'] = offset+last_use[row['state']]
        row['matures_before_last_eligible_decision'] = bool(row['label_arrival_clock'] < row['last_eligible_decision_clock'])
    metrics = dict(monitor_extra_query_cost=monitor.query_extra,
                   monitor_label_cost=monitor.label_cost, monitor_requested=len(monitor.queried),
                   monitor_labels=len(monitor.labels), monitor_rows_used=len(monitor.rows),
                   monitor_pending=len(monitor.pending),
                   monitor_query_overlap=len(monitor.queried)-int(monitor.query_extra),
                   monitor_planned=maximum_queries,
                   monitor_useless_horizon=sum(not r['matures_before_last_eligible_decision'] for r in rows),
                   supported_decision_points=support_points, decision_points=decision_points,
                   gate_flips=gate_flips, suspension_decisions=suspensions,
                   revalidation_decisions=revalidations)
    return choices, metrics, rows, updates, traces, value_rows, reference_choices


FRESH_CONFIGS = {
    'fresh_recent': dict(window=8., minimum_households=4),
    'fresh_cumulative': dict(window=None, minimum_households=8),
}


def fresh_evidence(rows, state, clock, price, window=8., minimum_households=4):
    """Household-clustered fresh paired net gain, with no initial-audit prior.

    The 1.645 working upper bound is an acquisition heuristic, not an anytime
    risk certificate. A row must have matured strictly before the decision.
    """
    groups = {}
    for row in rows:
        arrival = float(row['label_arrival_clock'])
        if row['state'] != state or not arrival < clock:
            continue
        if window is not None and arrival < clock - window:
            continue
        groups.setdefault(row['household_id'], []).append(float(row['fitted_actual_gain']) - price)
    values = np.asarray([np.mean(v) for _, v in sorted(groups.items())], dtype=float)
    count = len(values)
    supported = count >= minimum_households
    mean = float(values.mean()) if count else 0.
    se = float(values.std(ddof=1) / np.sqrt(count)) if count > 1 else 0.
    upper = mean + 1.645 * se
    return dict(supported=bool(supported), fresh_households=count,
                fresh_rows=sum(map(len, groups.values())), mean_net_gain=mean,
                standard_error=se, upper_net_gain=upper,
                suspend=bool(supported and upper < 0.),
                window=window if window is not None else -1.)


def fresh_policy(meta, qd, base, target, audit_rows, receipt, evidence, c, budget,
                 price, variant='fresh_recent', minimum_households=None):
    """Exact v12 paid monitoring with a fresh, observable-state veto."""
    cfg = dict(FRESH_CONFIGS[variant])
    if minimum_households is not None:
        cfg['minimum_households'] = minimum_households
    config = v12.learner_config(c)
    n = len(meta['state']); cap = int(np.floor(budget*n))
    choices = np.full(n, -1, dtype=int)
    reference_choices = np.full(n, -1, dtype=int)
    offset = receipt['deployment_launch_clock']
    ticks, plans, last_use = v12.monitor_schedule(meta, qd, evidence, c, price, True)
    remaining_queries = sum(map(len, plans)); maximum_queries = remaining_queries
    mon = v12.MaturedMonitor(meta, qd, base, target, c, offset)
    model = v11.fit_gain(audit_rows, config)
    traces, values, updates = [], [], []
    spent = 0.; supported_points = decision_points = suspensions = gate_flips = 0
    for tick, picks in zip(ticks, plans):
        clock = offset + float(tick)
        ready = mon.settle(clock)
        if ready and len(mon.rows) >= c['v11']['monitor_min_mature_rows']:
            fade = float(np.exp(-len(mon.rows)/c['v11']['monitor_initial_weight_decay']))
            model = v11.fit_gain(audit_rows+mon.rows, config,
                                extra_weights=[fade]*len(audit_rows)+[1.]*len(mon.rows))
            updates.append(dict(clock=clock, mature_rows=len(mon.rows), initial_weight=fade,
                                model_sha256=v11.score_digest(model),
                                latest_label=max(r['label_arrival_clock'] for r in mon.rows)))
        allowed = v12.frozen_eligibility(meta, evidence, price)
        allowed['eligible'][0] &= v11.predict_gain(meta, model, 0.)[0] > price
        allowed['eligible'][:, qd['cutoff'] < tick] = False
        now = np.flatnonzero(qd['cutoff'] == tick)
        upfront = receipt['total_upfront_cost']+spent+mon.query_extra+mon.label_cost+3.*remaining_queries
        reference = v10.fast_actions(meta['base_score'], allowed, cap, price, upfront)
        if reference is None:
            reference = np.full(n, -1, dtype=int)
        reference_choices[now] = reference[now]
        for state in (1, 2):
            estimate = fresh_evidence(mon.rows, state, clock, price, **cfg)
            state_now = now[(meta['state'][now] == state) & allowed['eligible'][0, now]]
            decision_points += bool(len(state_now))
            supported_points += bool(len(state_now) and estimate['supported'])
            if estimate['suspend']:
                mask = meta['state'] == state
                suspensions += int(np.sum(reference[state_now] == 0))
                allowed['eligible'][0, mask] = False
            values.append(dict(tick=float(tick), clock=clock, state=state,
                               mature_rows=len(mon.rows), initial_audit_used_in_fresh_bound=False,
                               action='suspend' if estimate['suspend'] else 'v12', **estimate))
        remaining = v10.fast_actions(meta['base_score'], allowed, cap, price, upfront)
        if remaining is None:
            remaining = np.full(n, -1, dtype=int)
        choices[now] = remaining[now]
        gate_flips += int(np.sum(choices[now] != reference[now]))
        spent += int(np.sum(choices[now] == 0))
        mon.request(picks, choices, clock)
        remaining_queries -= len(picks)
        assert receipt['total_upfront_cost']+spent+mon.query_extra+mon.label_cost <= cap+1e-9
        traces.append(dict(tick=float(tick), clock=clock, monitor_queries=len(picks),
                           matured_rows_used=len(mon.rows), deployment_queries=int(np.sum(choices[now] == 0)),
                           cumulative_deployment_cost=spent,
                           cumulative_monitor_extra=mon.query_extra+mon.label_cost,
                           remaining_planned_queries=remaining_queries,
                           reserved_future_cost=3.*remaining_queries,
                           model_sha256=v11.score_digest(model)))
    rows = mon.rows+mon.pending
    for row in rows:
        row['last_eligible_decision_clock'] = offset+last_use[row['state']]
        row['matures_before_last_eligible_decision'] = bool(row['label_arrival_clock'] < row['last_eligible_decision_clock'])
    metrics = dict(monitor_extra_query_cost=mon.query_extra, monitor_label_cost=mon.label_cost,
                   monitor_requested=len(mon.queried), monitor_labels=len(mon.labels),
                   monitor_rows_used=len(mon.rows), monitor_pending=len(mon.pending),
                   monitor_query_overlap=len(mon.queried)-int(mon.query_extra),
                   monitor_planned=maximum_queries,
                   monitor_useless_horizon=sum(not r['matures_before_last_eligible_decision'] for r in rows),
                   supported_decision_points=supported_points, decision_points=decision_points,
                   gate_flips=gate_flips, suspension_decisions=suspensions, revalidation_decisions=0)
    return choices, metrics, rows, updates, traces, values, reference_choices


def study_seed(seed, c, rates, responses=None):
    """Use the exact frozen source/data generators; only acquisition policies differ."""
    cfg, a = c['study'], c['v11']
    output = {k: [] for k in ('per_seed', 'monitor_queries', 'monitor_updates', 'stream_trace', 'monitor_values', 'audit_queries', 'receipts', 'model_audits')}
    selected_responses = responses or list(cfg['response_types'])
    budget, price = .5, .02
    for ci, (condition, scenario) in enumerate(c['v10']['scenarios'].items()):
        for ri, (response_name, response) in enumerate(cfg['response_types'].items()):
            if response_name not in selected_responses:
                continue
            tag = a['rng_tag_base']+ci*100000+ri*10000
            common = dict(seed=seed, condition=condition, response_type=response_name,
                          budget_per_case=budget, price=price)
            ch, trans, start, public, public_ids = v5.public_model(seed, tag, scenario['source_family'], c, response['interaction'])
            train = v8.generated(seed, tag+10, cfg['fit_households'], scenario['fit_family'], True, False, c, response)
            x, y = v5.transformed(train, ch, trans)
            weights, _ = v5.fit_dp(seed, tag+20, x, y, start, 'full', cfg['state_weights'], c, cfg['fit_households'])
            qp = v5.query_data(seed, tag+25, public, ch, c)
            public_meta = v11.metadata(public, ch, weights, trans, qp, c)
            current = v8.generated(seed, tag+13, a['audit_pool_households'], scenario['audit_family'], True, True, c, response)
            qa = v5.query_data(seed, tag+23, current, ch, c)
            plan = v6.sentinel_plan(seed, tag+33, current, qa, c)
            collector = v11.AuditCollector(current, ch, weights, trans, qa, plan, c)
            fixed = collector.buy(range(a['fixed_audit_households']), range(4, 12), 0., 0)
            receipt = v12.row_receipt(fixed, c)
            evidence, _ = v10.audit_evidence(fixed, c)
            initial_model = v11.fit_gain(fixed, v12.learner_config(c))
            initial_hash = v11.score_digest(initial_model)
            test = v8.generated(seed, tag+12, cfg['test_households'], scenario['test_family'], True, True, c, response)
            qt = v5.query_data(seed, tag+22, test, ch, c)
            meta = v11.metadata(test, ch, weights, trans, qt, c)
            _, base, target = v6.baseline_prediction(test, ch, weights, trans)
            n = base.size
            ids = public_ids + train.ids + current.ids + test.ids
            assert len(ids) == len(set(ids))
            screen = v10.source_screen(public_meta, c, budget, price, n)
            no = np.full(n, -1, dtype=int)
            policies = [('none', None), ('sensitivity_optional', None), ('anchor_static', None),
                        ('anchor_monitor_horizon', None), ('boundary_reimplementation', .01),
                        ('future_information_oracle', None)]
            policies += [(f'mpv_{variant}', rate) for rate in rates for variant in ('point', 'lower', 'safe')]
            policies += [(variant, None) for variant in FRESH_CONFIGS]
            output['audit_queries'].extend(common | row for row in fixed)
            output['receipts'].append(common | receipt)
            for policy, rate in policies:
                label = common | dict(policy=policy, process_rate=rate if rate is not None else -1.)
                monitor = _empty_monitor()
                rows, updates, trace, values = [], [], [], []
                upfront = 0.
                comparison_choices = None
                if policy == 'none':
                    choices = no
                elif policy == 'sensitivity_optional':
                    costs = np.array([s['cost'] for s in c['acquisition']['sources']])
                    choices = v6.actions(meta['base_score'], meta, costs, int(np.floor(budget*n)), price, 0., 'total_cap')
                elif policy == 'future_information_oracle':
                    # Evaluation only: full future outcomes/readings, free oracle information.
                    upfront = receipt['total_upfront_cost']
                    delta = meta['sensitivity']*meta['query_gain'][0]*(qt['readings'][0].ravel()-meta['query_mean'][0])
                    exact_gain = v12.actual_gain(np.broadcast_to(target, base.shape).ravel()-base.ravel(), delta)
                    scores = np.full_like(meta['base_score'], -np.inf)
                    scores[0] = exact_gain
                    choices = v10.fast_actions(scores, v11.allowed_fast(meta), int(np.floor(budget*n)), price, upfront)
                elif not screen:
                    choices = no
                else:
                    upfront = receipt['total_upfront_cost']
                    if policy == 'anchor_static':
                        choices = v12.veto_choice(meta, evidence, initial_model, c, budget, price, upfront)
                    elif policy == 'anchor_monitor_horizon':
                        choices, old, rows, updates, trace = v12.anchored_monitor(meta, qt, base, target, fixed, receipt, evidence, c, budget, price, True)
                        monitor.update(old)
                    elif policy in FRESH_CONFIGS:
                        choices, monitor, rows, updates, trace, values, comparison_choices = fresh_policy(meta, qt, base, target, fixed, receipt, evidence, c, budget, price, policy)
                    else:
                        variant = policy.removeprefix('mpv_')
                        choices, monitor, rows, updates, trace, values, comparison_choices = mpv_policy(meta, qt, base, target, fixed, receipt, evidence, c, budget, price, variant, rate)
                assert choices is not None
                metrics, _ = v8.evaluate(base, target, meta, qt, choices, c, 'fitted')
                total = upfront+metrics['actual_deployment_cost']+monitor['monitor_extra_query_cost']+monitor['monitor_label_cost']
                assert total <= np.floor(budget*n)+1e-9
                allowed = v12.frozen_eligibility(meta, evidence, price)['eligible'][0]
                forbidden = int(np.sum((choices >= 0) & ~allowed)) if policy.startswith(('mpv_', 'fresh_')) or policy == 'boundary_reimplementation' else 0
                assert forbidden == 0
                point_gain = point_flips = 0.
                if comparison_choices is not None:
                    # Post-execution diagnostic; these payloads never feed the policy.
                    delta = meta['sensitivity']*meta['query_gain'][0]*(qt['readings'][0].ravel()-meta['query_mean'][0])
                    exact_gain = v12.actual_gain(np.broadcast_to(target, base.shape).ravel()-base.ravel(), delta)
                    changed = (choices == 0).astype(int)-(comparison_choices == 0).astype(int)
                    point_flips = int(np.count_nonzero(changed))
                    point_gain = float(np.sum((exact_gain-price)*changed)/n)
                output['per_seed'].append(label | metrics | monitor | dict(decision_cases=n,
                    upfront_total_cost=upfront, total_actual_cost=total, price_component=price*total/n,
                    total_objective_mse_plus_price=metrics['mse_mean']+price*total/n,
                    deployment_launch_clock=receipt['deployment_launch_clock'] if upfront else 0.,
                    launch_opportunity_cost_in_J=False, monitor_delay=c['forecast_lead']+c['v10']['label_extra_delay'],
                    screen_pass=bool(screen), decision_sha256=v8.digest_arrays(choices),
                    anchor_forbidden_purchases=forbidden, oracle_only=policy == 'future_information_oracle',
                    decision_point_flips=point_flips, decision_point_counterfactual_J_gain=point_gain,
                    original_v13_equivalence_verified=False))
                for key, content in [('monitor_queries', rows), ('monitor_updates', updates), ('stream_trace', trace), ('monitor_values', values)]:
                    output[key].extend(label | row for row in content)
            assert initial_hash == v11.score_digest(initial_model)
            output['model_audits'].append(common | dict(initial_model_sha256=initial_hash,
                cohorts_disjoint=True, exact_v12_source_used=True, source_prediction_frozen=True))
    return output
