"""Frozen baseline adapters and physical-hour expert aggregation."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import importlib.util
from collections import deque
from pathlib import Path
import sys
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location('market_v14_frozen_for_v15', ROOT/'v14/market/methods.py')
v14 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = v14
_SPEC.loader.exec_module(v14)
v12 = v14.v12
EXPERTS = ('legacy_full', 'v11_input', 'residual_endpoint', 'direct_endpoint', 'residual_recent')
PRIOR = (.30, .30, .15, .20, .05)
CANDIDATES = (
    dict(name='time_direct_h24', half_life_hours=24., eta=.1, recent_hours=24., prior=PRIOR, selectable=True),
    dict(name='time_direct_h168', half_life_hours=168., eta=.1, recent_hours=24., prior=PRIOR, selectable=True),
)
ABLATIONS = (
    dict(name='origin_direct', half_life_hours=None, eta=.1, recent_origins=32, prior=PRIOR, selectable=False),
    dict(name='time_residual_h168', half_life_hours=168., eta=.1, recent_hours=24.,
         prior=(.45, .35, .15, 0., .05), selectable=False),
)
VARIANTS = CANDIDATES + ABLATIONS
BASELINES = ('legacy_full', 'legacy_early', 'v11_input', 'v11_endpoint',
             'residual_endpoint', 'direct_endpoint', 'residual_global', 'residual_recent_guard')


def zero_correction(raw, correction):
    raw = np.asarray(raw)
    correction = np.asarray(correction)
    return np.where(correction == 0., raw, np.maximum(0., raw + correction))


def loss_interval_mass(hours, half_life_hours):
    """Integral of a unit loss over one observed native interval, in hours."""
    if hours <= 0. or not np.isfinite(hours):
        raise ValueError('native interval must be positive')
    lam = np.log(2.) / float(half_life_hours)
    return float(-np.expm1(-lam * hours) / lam)


def decay_loss(accumulated, elapsed_hours, half_life_hours):
    if elapsed_hours < -1e-9:
        raise ValueError('feedback clock moved backwards')
    return np.asarray(accumulated) * np.exp2(-max(0., elapsed_hours) / half_life_hours)


def anchored_weights(accumulated, prior, eta=.1, floor=.2):
    prior = np.asarray(prior, float)
    if (len(prior) != 5 or not np.isfinite(accumulated).all() or
            not np.isfinite(prior).all() or (prior < 0).any() or prior.sum() <= 0):
        return np.array([1., 0., 0., 0., 0.])
    positive = prior > 0
    logw = np.full(5, -np.inf)
    logw[positive] = np.log(prior[positive]) - eta * np.asarray(accumulated)[positive]
    weights = np.exp(logw - np.max(logw))
    weights /= weights.sum()
    weights *= 1. - floor
    weights[0] += floor
    return weights


def delayed_time_hedge(predictions, y, state, origins, test_index, gate_index,
                       path_probabilities, horizon_steps, step_hours, variant,
                       anchor_floor=.20, save_stride_hours=24.):
    """Forecast on valid clocks; read targets only from matured origins.

    Missing clock intervals age evidence but never generate feedback. Every
    newly matured origin contributes one path-weighted vector of losses from
    its originally issued experts. Gate outcomes only set scale/recent bias.
    """
    y = np.asarray(y, float)
    state = np.asarray(state, int)
    origins = np.asarray(origins, float)
    clocks = origins * float(step_hours)
    te, gate = np.asarray(test_index, int), np.asarray(gate_index, int)
    wp = np.asarray(path_probabilities, float)
    horizon_hours = float(horizon_steps * step_hours)
    if (state.shape != (4, len(y)) or not len(te) or not len(gate) or horizon_hours <= 0 or
            (np.diff(origins) <= 0).any() or (np.diff(te) <= 0).any() or
            not np.isclose(wp.sum(), 1.) or (wp < 0).any()):
        raise ValueError('invalid dimensions, clocks or path probabilities')
    if (clocks[gate] + horizon_hours > clocks[te[0]] + 1e-9).any():
        raise ValueError('gate target has not matured before first issue')
    if not np.isin(state, [0, 1, 2]).all():
        raise ValueError('unknown availability state')
    raw = np.asarray(predictions['residual_endpoint'], float)
    legacy = np.asarray(predictions['legacy_full'], float)
    incumbent = np.asarray(predictions['v11_input'], float)
    direct = np.asarray(predictions['direct_endpoint'], float)
    scale = float((wp[:, None] * np.abs(raw[:, gate] - y[gate])).sum() / len(gate))
    if not np.isfinite(scale):
        raise ValueError('gate normalization must be finite')
    scale = max(scale, 1e-8)
    half_life = variant['half_life_hours']
    origin_mode = half_life is None
    memory_count = variant.get('recent_origins')
    histories = [deque(maxlen=memory_count) for _ in range(3)]

    def add_error(j):
        for s in range(3):
            mask = (state[:, j] == s) & np.isfinite(raw[:, j])
            mass = float(wp[mask].sum())
            if mass:
                error = float((wp[mask] * (y[j] - raw[mask, j])).sum() / mass)
                histories[s].append((float(clocks[j] + horizon_hours), error))

    for j in gate:
        add_error(j)
    n = len(te)
    issued = np.empty((4, n, 5))
    valid_expert = np.empty((4, n, 5), bool)
    weights = np.empty((4, n, 5))
    result = np.empty((4, n))
    bias_trace = np.empty((n, 3))
    accumulated = np.zeros(5)
    accumulator_clock = float(clocks[te[0]])
    interval_mass = 1. if origin_mode else loss_interval_mass(step_hours, half_life)
    next_due = 0
    fallback_count = 0
    logs, events = [], []
    last_logged_clock = -np.inf
    maximum_recent_age = 0.
    for pos, j in enumerate(te):
        clock = float(clocks[j])
        while next_due < pos and clocks[te[next_due]] + horizon_hours <= clock + 1e-9:
            k = te[next_due]
            maturity = float(clocks[k] + horizon_hours)
            if not np.isfinite(y[k]):
                raise ValueError('matured evaluation target is not observed')
            if not origin_mode:
                accumulated = decay_loss(accumulated, maturity - accumulator_clock, half_life)
                accumulator_clock = maturity
            losses = np.clip(np.abs(issued[:, next_due] - y[k]) / scale, 0., 10.)
            losses = np.where(valid_expert[:, next_due], losses, 10.)
            accumulated += interval_mass * (wp[:, None] * losses).sum(axis=0)
            add_error(k)
            events.append((int(k), float(clocks[k]), maturity, clock, float(step_hours)))
            next_due += 1
        if not origin_mode:
            accumulated = decay_loss(accumulated, clock - accumulator_clock, half_life)
            accumulator_clock = clock
            cutoff = clock - variant['recent_hours']
            for h in histories:
                while h and h[0][0] <= cutoff + 1e-9:
                    h.popleft()
            for h in histories:
                if h:
                    maximum_recent_age = max(maximum_recent_age, clock - h[0][0])
        bias = np.array([np.clip(np.median([v for _, v in h]), -scale, scale) if h else 0.
                         for h in histories])
        bias_trace[pos] = bias
        experts = np.column_stack((legacy[:, j], incumbent[:, j], raw[:, j], direct[:, j],
                                   zero_correction(raw[:, j], bias[state[:, j]])))
        if not np.isfinite(legacy[:, j]).all() or (legacy[:, j] < 0).any():
            raise ValueError('required legacy fallback is invalid')
        valid = np.isfinite(experts) & (experts >= 0.)
        q = anchored_weights(accumulated, variant['prior'], variant['eta'], anchor_floor)
        changed = pos > 0 and (state[:, j] != state[:, te[pos-1]]).any()
        log_now = clock - last_logged_clock >= save_stride_hours or changed or pos == n-1
        for p in range(4):
            qp = q.copy()
            active = np.asarray(variant['prior']) > 0.
            if not valid[p, active].all():
                qp = np.array([1., 0., 0., 0., 0.])
                fallback_count += 1
            experts[p, ~valid[p]] = legacy[p, j]
            issued[p, pos] = experts[p]
            valid_expert[p, pos] = valid[p]
            weights[p, pos] = qp
            result[p, pos] = float(qp @ experts[p])
            if log_now:
                s = int(state[p, j])
                logs.append(dict(position=pos, issue_origin=float(origins[j]), issue_hour=clock,
                                 path=p, state=s, bias=float(bias[s]),
                                 recent_observations=len(histories[s]),
                                 latest_matured_issue_hour=float(clocks[te[next_due-1]]) if next_due else None,
                                 **{f'weight_{name}':float(qp[e]) for e, name in enumerate(EXPERTS)}))
        if log_now:
            last_logged_clock = clock
    ev = np.asarray(events, dtype=float).reshape(-1, 5)
    diagnostic = dict(scale_from_gate=scale, horizon_hours=horizon_hours, native_interval_hours=step_hours,
                      half_life_hours=half_life, interval_loss_mass=interval_mass,
                      final_accumulated_loss=accumulated.tolist(),
                      final_weights=weights[0, -1].tolist(),
                      minimum_anchor_weight=float(weights[:, :, 0].min()),
                      updated_origins=next_due, pending_origins=n-next_due,
                      observed_feedback_hours=float(next_due * step_hours),
                      issue_count=n, origin_updates_unique=len(set(ev[:, 0])) == next_due,
                      update_maturity_passed=bool((ev[:, 2] <= ev[:, 3] + 1e-9).all()),
                      maximum_recent_age_hours=maximum_recent_age if not origin_mode else None,
                      fallback_count=fallback_count, gate_observations=len(gate), future_target_uses=0,
                      selector_uses_scenario_identity=False)
    raw_trace = dict(issued_experts=issued, weights=weights, expert_valid=valid_expert,
                     bias=bias_trace, maturity_events=ev)
    return result, logs, ev, diagnostic, raw_trace
