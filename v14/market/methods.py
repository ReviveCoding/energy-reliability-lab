"""Maturity-checked residual expert aggregation for MarketForge-QTR-Energy."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import importlib.util
from collections import deque
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location('market_v12_for_v14', ROOT/'baseline/v12/market/methods.py')
v12 = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = v12
_SPEC.loader.exec_module(v12)
EXPERTS = ('legacy_full', 'v11_input', 'residual_endpoint', 'residual_recent')
VARIANTS = tuple(dict(name=f'{kind}_eta{eta:g}', eta=eta,
                     share=0. if kind == 'exponential' else .01,
                     state_pool=64. if kind == 'pooled' else None)
                 for kind in ('exponential', 'fixed_share', 'pooled') for eta in (.02, .10))


def floor_weights(weights, floor=.20):
    q = np.asarray(weights, float)
    if q.shape != (4,) or not np.isfinite(q).all() or q.sum() <= 0 or (q < 0).any():
        return np.array([1., 0., 0., 0.])
    q = q / q.sum()
    return (1. - floor) * q + floor * np.array([1., 0., 0., 0.])


def update_weights(weights, losses, eta, share, prior):
    # Losses are comparable native-MAE values divided by a gate-only scale.
    ll = np.clip(np.asarray(losses, float), 0., 10.)
    logw = np.log(np.maximum(weights, 1e-300)) - eta * ll
    logw -= np.max(logw)
    out = np.exp(logw)
    out /= out.sum()
    return (1. - share) * out + share * prior


def zero_correction(early, residual, strength):
    if strength == 0:
        return np.asarray(early).copy()
    return np.maximum(0., np.asarray(early) + strength * np.asarray(residual))


def delayed_hedge(predictions, y, state, origins, test_index, gate_index,
                  path_probabilities, horizon_steps, variant,
                  prior=(.45, .35, .15, .05), anchor_floor=.20,
                  bias_window=32, save_stride=48):
    """Issue forecasts before outcomes; update each origin once at maturity.

    The algorithm receives the full target array only as a simulation store.
    Every indexing operation involving a target is on gate rows already known
    at first issue or a past issue whose target interval has fully elapsed.
    """
    y = np.asarray(y, float)
    state = np.asarray(state, int)
    origins = np.asarray(origins, int)
    te = np.asarray(test_index, int)
    gate = np.asarray(gate_index, int)
    wpath = np.asarray(path_probabilities, float)
    if state.shape != (4, len(y)) or len(te) == 0 or horizon_steps < 1:
        raise ValueError('invalid dimensions or maturity horizon')
    if (np.diff(origins) <= 0).any() or not np.isclose(wpath.sum(), 1.):
        raise ValueError('invalid issue clocks or path probabilities')
    if (origins[gate] + horizon_steps > origins[te[0]]).any():
        raise ValueError('gate target has not matured before first issue')
    prior = np.asarray(prior, float)
    prior = prior/prior.sum()
    gw = prior.copy()
    sw = np.tile(prior, (3, 1))
    counts = np.zeros(3)
    histories = [deque(maxlen=bias_window) for _ in range(3)]
    raw = np.asarray(predictions['residual_endpoint'])
    legacy = np.asarray(predictions['legacy_full'])
    incumbent = np.asarray(predictions['v11_input'])
    scale = float(np.sum(wpath[:, None] * abs(raw[:, gate] - y[gate])) / len(gate))
    scale = max(scale, 1e-8)
    # Only already released gate errors warm up the three scalar corrections.
    for j in gate:
        for s in range(3):
            mask = state[:, j] == s
            mass = float(wpath[mask].sum())
            if mass:
                histories[s].append(float(np.sum(wpath[mask] * (y[j] - raw[mask, j])) / mass))
    n = len(te)
    issued = np.empty((4, n, 4))
    result = np.empty((4, n))
    weights = np.empty((4, n, 4))
    logs = []
    update_events = []
    next_due = 0
    latest = -1
    fallback_count = 0
    for pos, j in enumerate(te):
        clock = int(origins[j])
        while next_due < pos and origins[te[next_due]] + horizon_steps <= clock:
            k = te[next_due]
            losses = np.abs(issued[:, next_due, :] - y[k]) / scale
            gw = update_weights(gw, (wpath[:, None] * losses).sum(axis=0),
                                variant['eta'], variant['share'], prior)
            for s in range(3):
                mask = state[:, k] == s
                mass = float(wpath[mask].sum())
                if mass:
                    losses_s = (wpath[mask, None] * losses[mask]).sum(axis=0) / mass
                    sw[s] = update_weights(sw[s], losses_s, variant['eta'] * mass,
                                           variant['share'] * mass, prior)
                    counts[s] += mass
                    finite = mask & np.isfinite(raw[:, k])
                    valid_mass = float(wpath[finite].sum())
                    if valid_mass:
                        histories[s].append(float(np.sum(wpath[finite] * (y[k] - raw[finite, k])) / valid_mass))
            latest = int(origins[k])
            update_events.append((int(k), latest, latest + horizon_steps, clock))
            next_due += 1
        bias = np.array([np.clip(np.median(h), -scale, scale) if h else 0. for h in histories])
        experts = np.column_stack((legacy[:, j], incumbent[:, j], raw[:, j],
                                   np.maximum(0., raw[:, j] + bias[state[:, j]])))
        for p in range(4):
            s = state[p, j]
            if variant['state_pool'] is not None:
                frac = counts[s] / (counts[s] + variant['state_pool'])
                q = frac * sw[s] + (1.-frac) * gw
            else:
                q = gw
            q = floor_weights(q, anchor_floor)
            if not np.isfinite(experts[p]).all() or (experts[p] < 0).any():
                q = np.array([1., 0., 0., 0.])
                experts[p] = np.where(np.isfinite(experts[p]), np.maximum(experts[p], 0.), legacy[p, j])
                fallback_count += 1
            issued[p, pos] = experts[p]
            weights[p, pos] = q
            result[p, pos] = float(q @ experts[p])
            changed = pos > 0 and state[p, j] != state[p, te[pos-1]]
            if pos % save_stride == 0 or changed or pos == n-1:
                logs.append(dict(position=pos, issue_origin=clock, path=p, state=int(s),
                                 latest_matured_origin=latest, bias=float(bias[s]),
                                 state_matured_mass=float(counts[s]), transition=bool(changed),
                                 **{f'weight_{name}':float(q[k]) for k, name in enumerate(EXPERTS)}))
    diagnostic = dict(scale_from_gate=scale, final_global_weights=floor_weights(gw, anchor_floor).tolist(),
                      minimum_anchor_weight=float(weights[:, :, 0].min()),
                      updated_origins=next_due, pending_origins=n-next_due,
                      issue_count=n, origin_updates_unique=len(set(e[0] for e in update_events)) == next_due,
                      update_maturity_passed=all(e[2] <= e[3] for e in update_events),
                      maximum_state_feature=2, fallback_count=fallback_count,
                      gate_observations=len(gate), future_target_uses=0)
    return result, logs, np.asarray(update_events, dtype=np.int64), diagnostic
