"""Delayed tail experiments with frozen experts and an isolated known-law arm."""
from __future__ import annotations
import numpy as np
from scipy.special import softmax
from reference import v5, v4, v3, v2, original, tails, IssuedMixture, SignedLedger
from local_loss import endpoint_matrix, arrival_matrix, record, new_learner


def run_stream(cal, cal_releases, y, releases, cfg, scale=1., centers=None, law=None, keep=False):
    n, alpha, eta = len(y), cfg['alpha'], cfg['mixture_eta']
    experts = cfg['experts']; k = len(experts)
    policies = {name: v3.Policy(name, cal, cfg) for name in experts}
    kinds = ['endpoint', 'arrival']
    oracle_kinds = ['prior_oracle', 'conditional_oracle'] if law is not None else []
    families = ['matured', 'gaussian']+kinds+oracle_kinds
    specs = {'gradient_'+kind: kind for kind in families}
    names = experts+['mix_uniform']+list(specs)
    bounds = {name: np.empty((n, 2)) for name in names}
    weights = {name: np.empty((n, k)) for name in ['mix_uniform']+list(specs)}
    frozen = {name: [] for name in specs}
    ledgers = {name: SignedLedger(k) for name in specs}
    model = v4.FiltrationModel(cal, cal_releases, cfg['risk_window'])
    expert_model = original.MaturedRiskModel(cal, cal_releases, cfg['risk_window'])
    initial = policies[experts[0]]
    score_scale = max(1e-8, float(v2.interval_score(cal, -initial.left, initial.right, alpha).mean()))
    direct = {(kind, stage): new_learner(kind, cfg) for kind in kinds for stage in range(3)}
    reference_records = {}; issued_rates = []
    arrival_matrices = {}; metric_clocks = {}; pending_metrics = set()
    hints, common, issue_rows, weight_rows, event_rows = [], [], [], [], []
    matured = 0; max_error = {name: 0. for name in specs}

    def support_at(i):
        return -float(centers[i])/scale if centers is not None else None

    def oracle_tails(issue, i, stage):
        # The oracle sees only the arrived prefix and fixed DGP parameters.
        return law.tails(i, stage, releases[i, :stage], issue.lower, issue.upper)

    def hint(name, i, stage):
        kind, issue = specs[name], frozen[name][i]
        mean, sigma = model.prior if stage == 0 else model.predict('joint', stage, releases[i])
        value, q = v5.expected_mixture_gradient(issue, mean, sigma, support_at(i))
        features = tails.make_features(issue, q, mean, sigma, support_at(i))
        if kind in kinds:
            q = direct[(kind, stage)].predict(*features)
            value = v5.gradient_from_tails(issue, q)
        elif kind in oracle_kinds:
            q = (law.tails(i, 0, [], issue.lower, issue.upper) if kind == 'prior_oracle'
                 else oracle_tails(issue, i, stage))
            value = v5.gradient_from_tails(issue, q)
        if kind == 'gaussian':
            gm = tails.geometry_matrix(issue, score_scale)
            em = endpoint_matrix(issue, score_scale, issued_rates[i])
            recs = {'endpoint': record(issue, features, em),
                    'arrival': record(issue, features, np.zeros((2, 2)))}
            reference_records[(i, stage)] = recs
            pending_metrics.add((i, stage))
            for cal_kind in ['gaussian']+kinds+oracle_kinds:
                qt = (q.copy() if cal_kind == 'gaussian' else oracle_tails(issue, i, stage)
                      if cal_kind == 'conditional_oracle' else law.tails(i, 0, [], issue.lower, issue.upper)
                      if cal_kind == 'prior_oracle' else direct[(cal_kind, stage)].predict(*features))
                common.append((i, stage, cal_kind, qt.copy(), gm.copy(), em.copy(), issue.lower, issue.upper))
        hints.append((name, i, stage, value.copy(), q.copy()))
        return value

    def replace(name, i, event, stage, value, clock):
        delta = ledgers[name].replace(i, event, stage, value)
        if keep and name in cfg['trace_methods']:
            event_rows.append(dict(clock=clock, issue_id=i, method=name, stage=stage,
                delta_l2=float(np.linalg.norm(delta)), ledger_error=ledgers[name].error()))

    for clock in range(n):
        for stage, lag in enumerate(cfg['release_lags'], 1):
            i = clock-lag
            if i < 0:
                continue
            if stage < 3:
                coef, sigma = expert_model.params[stage-1]
                mean = float(coef[0]+coef[1]*releases[i, stage-1])
                for policy in policies.values():
                    policy.early(i, stage, mean, sigma)
                for name, kind in specs.items():
                    if kind != 'matured':
                        replace(name, i, (i, stage), stage+1, hint(name, i, stage), clock)
            else:
                final_y = float(y[i])
                for policy in policies.values():
                    policy.final(i, final_y)
                for name in specs:
                    replace(name, i, (i, 'final'), 4, v5.mixture_gradient(frozen[name][i], final_y), clock)
                for (kind, st), learner in direct.items():
                    assert metric_clocks[(i, st)] < clock, 'metric must precede target maturity'
                    learner.append(reference_records[(i, st)][kind], final_y, i+lag, clock)
                for st in range(3):
                    del reference_records[(i, st)]
                model.append(final_y, releases[i], i+lag, clock)
                expert_model.append_matured(final_y, releases[i]); matured += 1
        if clock and clock % cfg['risk_refit_period'] == 0:
            model.fit(); expert_model.fit()
        if clock and clock % cfg['tail_refit_period'] == 0:
            for learner in direct.values():
                learner.fit(clock)
        support = support_at(clock)
        for name, policy in policies.items():
            bounds[name][clock] = policy.issue(clock, support)
        b = np.array([bounds[name][clock] for name in experts])
        w = np.full(k, 1/k)
        bounds['mix_uniform'][clock], weights['mix_uniform'][clock] = w@b, w
        rate = eta/np.sqrt(1+matured)
        issued_rates.append(rate)
        for name, kind in specs.items():
            ledger = ledgers[name]
            w = softmax(-rate*(ledger.total-ledger.total.mean())/score_scale)
            issue = IssuedMixture.freeze(clock, b, w, alpha)
            frozen[name].append(issue)
            bounds[name][clock] = [issue.lower, issue.upper]; weights[name][clock] = w
            ledger.issue(clock)
            if kind != 'matured':
                replace(name, clock, (clock, 'prior'), 1, hint(name, clock, 0), clock)
            if clock % 128 == 0:
                max_error[name] = max(max_error[name], ledger.error())
            if keep:
                weight_rows.append(dict(clock=clock, method=name, matured_count=matured,
                    **dict(zip(experts, map(float, w)))))
        if keep:
            for name in names:
                issue_rows.append(dict(issue_id=clock, method=name, lower=float(bounds[name][clock, 0]),
                    upper=float(bounds[name][clock, 1]), scale=scale,
                    center=float(centers[clock]) if centers is not None else 0.))

        # Stage 0 enters after its own issue and first affects the next forecast.
        # Stage 1/2 replacements precede issuance at their arrival clock.
        current = frozen['gradient_gaussian'][clock]
        ready = sorted(key for key in pending_metrics if key != (clock, 0))
        for i, stage in ready:
            affected_at = i+1 if stage == 0 else i+cfg['release_lags'][stage-1]
            assert affected_at == clock, 'first affected forecast must be exact'
            matrix = arrival_matrix(current, frozen['gradient_gaussian'][i], score_scale, rate)
            x, base, mask, _, lo, hi, issued_at = reference_records[(i, stage)]['arrival']
            reference_records[(i, stage)]['arrival'] = (x, base, mask, matrix.copy(), lo, hi, issued_at)
            arrival_matrices[(i, stage)] = matrix
            metric_clocks[(i, stage)] = clock
            pending_metrics.remove((i, stage))

    # Retrospective scoring starts only after all live decisions have been issued.
    expert_scores = np.column_stack([v2.interval_score(y, bounds[e][:, 0], bounds[e][:, 1], alpha) for e in experts])
    finals = {name: np.array([v5.mixture_gradient(issue, y[i]) for i, issue in enumerate(frozen[name])])
              for name in specs}
    stats = {}
    for name, i, stage, value, q in hints:
        err = (value-finals[name][i])/score_scale; err -= err.mean()
        issue = frozen[name][i]; z = np.array([y[i] < issue.lower, y[i] > issue.upper], float)
        a = stats.setdefault((name, stage), [0., 0., 0])
        a[0] += float(np.mean(err**2)); a[1] += float(np.mean((q-z)**2)); a[2] += 1
    stage_rows = [dict(method=name, stage=stage, hint_tangent_mse=a/c, tail_mse=b/c, n_records=c)
                  for (name, stage), (a, b, c) in stats.items()]
    cs = {}
    for i, stage, kind, q, gm, em, lo, hi in common:
        z = np.array([y[i] < lo, y[i] > hi], float); e = q-z
        a = cs.setdefault((stage, kind), [0., 0., 0., 0, 0., 0])
        a[0] += float(e@gm@e); a[1] += float(e@em@e)
        a[2] += float(np.mean(e**2)); a[3] += 1
        if (i, stage) in arrival_matrices:
            a[4] += float(e@arrival_matrices[(i, stage)]@e); a[5] += 1
    common_rows = [dict(stage=stage, calibrator=kind, common_tangent_mse=a/nr,
        common_endpoint_surrogate=b/nr, common_tail_mse=c/nr, n_records=nr,
        common_arrival_surrogate=d/na if na else np.nan, n_arrival_records=na)
        for (stage, kind), (a, b, c, nr, d, na) in cs.items()]
    rows = []
    for name in names:
        kind = specs.get(name, 'expert' if name in policies else 'fixed_weights')
        row = dict(method=name, family=kind, evaluation_only=(kind in oracle_kinds))
        row.update(v3._metrics(y, bounds[name], alpha, scale, centers))
        row.update(ledger_error=0., drained_ledger_error=0., policy_ledger_error=0.,
            issued_interval_error=0., jensen_violation=0., posterior_fit_count=model.fit_count,
            posterior_fit_rows=model.fit_rows, final_labels_used=matured, score_scale=score_scale,
            tail_fit_calls=0, tail_training_rows=0, tail_optimizer_iterations=0,
            tail_function_evaluations=0, tail_max_iteration_fits=0, hint_tangent_mse=np.nan,
            mean_weight_l1_vs_gaussian=0., mean_endpoint_abs_vs_gaussian=0.,
            arrival_metric_records=len(arrival_matrices),
            arrival_metric_latest_clock=max(metric_clocks.values()) if metric_clocks else -1)
        if name in policies:
            row['policy_ledger_error'] = policies[name].ledger.accounting_error()
        if name in weights:
            own = v2.interval_score(y, bounds[name][:, 0], bounds[name][:, 1], alpha)
            row['jensen_violation'] = float(max(0., np.max(own-(weights[name]*expert_scores).sum(1))))
            row['mean_weight_l1_vs_gaussian'] = float(np.abs(weights[name]-weights['gradient_gaussian']).sum(1).mean())
        row['mean_endpoint_abs_vs_gaussian'] = float(np.abs(bounds[name]-bounds['gradient_gaussian']).mean()*scale)
        if name in specs:
            ledger = ledgers[name]; row['ledger_error'] = max(max_error[name], ledger.error())
            row['issued_interval_error'] = float(np.max(abs(bounds[name]-np.array([[z.lower, z.upper] for z in frozen[name]]))))
            for i in range(n):
                if ledger.stages[i] < 4:
                    ledger.replace(i, (i, 'final'), 4, finals[name][i])
            row['drained_ledger_error'] = float(np.max(abs(ledger.total-finals[name].sum(0))))
            ss = [r for r in stage_rows if r['method'] == name]
            nr = sum(r['n_records'] for r in ss)
            if nr:
                row['hint_tangent_mse'] = sum(r['hint_tangent_mse']*r['n_records'] for r in ss)/nr
            if kind in kinds:
                learners = [direct[(kind, st)] for st in range(3)]
                for col, attr in [('tail_fit_calls', 'fit_calls'), ('tail_training_rows', 'fit_rows'),
                    ('tail_optimizer_iterations', 'optimizer_iterations'), ('tail_function_evaluations', 'function_evaluations'),
                    ('tail_max_iteration_fits', 'max_iteration_fits')]:
                    row[col] = sum(getattr(l, attr) for l in learners)
        rows.append(row)
    fit_rows = [dict(calibrator=kind, stage=stage, **r) for (kind, stage), learner in direct.items() for r in learner.fit_log]
    metric_rows = [dict(issue_id=i, stage=stage, first_affected_clock=metric_clocks[(i, stage)],
        target_matures_at=i+cfg['release_lags'][-1],
        trace=float(np.trace(matrix)), min_eigenvalue=float(np.linalg.eigvalsh(matrix)[0]))
        for (i, stage), matrix in sorted(arrival_matrices.items())] if keep else []
    return rows, stage_rows, common_rows, issue_rows, weight_rows, event_rows, fit_rows, metric_rows, bounds
