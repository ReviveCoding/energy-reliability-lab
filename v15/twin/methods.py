"""Separate endpoint adaptation with delayed empirical tail constraints.

Frozen forecasts are read-only imports. New selection uses originally issued
component endpoints and strictly matured targets. Empirical constraints have
no asserted out-of-sample guarantee; the outward variant separately provides
a pointwise tail-penalty monotonicity property relative to direct endpoints.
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

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('twin_v14_frozen_for_v15', ROOT / 'v14/twin/methods.py')
v14 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v14
_spec.loader.exec_module(v14)
v12, v4 = v14.v12, v14.v4
frozen_experts, fit_parameters = v14.frozen_experts, v14.fit_parameters
delayed_aggregate, native_metrics = v14.delayed_aggregate, v14.native_metrics
interval_score, recovery_time = v14.interval_score, v14.recovery_time
TAIL_METHODS = ('tail_separate', 'tail_outward', 'tail_lower_only')


def endpoint_penalty(y, q, endpoint, alpha=.2):
    return (2. / alpha) * (np.maximum(q - y, 0.) if endpoint == 0 else np.maximum(y - q, 0.))


def endpoint_loss(y, q, endpoint, alpha=.2):
    return (-q if endpoint == 0 else q) + endpoint_penalty(y, q, endpoint, alpha)


def constrained_fraction(base, candidate, y, indices, endpoint, cfg):
    """Exact piecewise-linear minimum on a continuous feasible interval.

    Tail penalty is convex in the interpolation fraction. Its sublevel set
    contains zero; its right boundary is found by bisection. The score minimum
    occurs at an endpoint or at a hinge breakpoint. The breakpoints derive
    from observed outcomes and are not a hand-chosen correction grid.
    """
    maximum = float(cfg['tail_maximum_fraction'])
    alpha = cfg['alpha']; histories = []
    for window in cfg['tail_windows']:
        ix = np.asarray(indices[-window:], dtype=int)
        b = base[ix, endpoint]; d = candidate[ix, endpoint] - b; yy = y[ix]
        tail0 = float(endpoint_penalty(yy, b, endpoint, alpha).mean())
        def feasible(a):
            return float(endpoint_penalty(yy, b + a * d, endpoint, alpha).mean()) <= tail0 + 1e-12
        if not feasible(maximum):
            lo, hi = 0., maximum
            for _ in range(40):
                mid = (lo + hi) / 2
                if feasible(mid):
                    lo = mid
                else:
                    hi = mid
            maximum = lo
        histories.append((ix, b, d, yy, tail0))
    if maximum < 1e-12:
        return 0., dict(feasible_maximum=maximum, lower_window_gain=0., selected_gain=0., tail_ratio=1.)
    _, b, d, yy, _ = histories[-1]
    nonzero = np.abs(d) > 1e-14
    knots = (yy[nonzero] - b[nonzero]) / d[nonzero]
    choices = np.unique(np.r_[0., maximum, knots[(knots > 0.) & (knots < maximum)]])
    losses = endpoint_loss(yy[:, None], b[:, None] + d[:, None] * choices[None, :], endpoint, alpha).mean(0)
    # Exact ties select smaller correction and always retain direct.
    chosen = float(choices[int(np.argmin(losses))])
    gains, ratios = [], []
    for ix, bb, dd, yv, tail0 in histories:
        correction = bb + chosen * dd
        gain = float((endpoint_loss(yv, bb, endpoint, alpha) - endpoint_loss(yv, correction, endpoint, alpha)).mean())
        margin = cfg['tail_margin_fraction'] * float(interval_score(yv, base[ix], alpha).mean())
        gains.append(gain - margin)
        tail = float(endpoint_penalty(yv, correction, endpoint, alpha).mean())
        ratios.append(tail / max(tail0, 1e-12))
    passed = min(gains) > 0.
    return (chosen if passed else 0.), dict(feasible_maximum=maximum, lower_window_gain=float(min(gains)),
        selected_gain=float(np.mean(gains)), tail_ratio=float(max(ratios)))


def repair_crossing(base, shift):
    """Radial shrinkage to direct preserves each endpoint's direct fraction."""
    q = base + shift
    factor = 1.
    if q[0] > q[1]:
        separation = float(shift[0] - shift[1])
        factor = max(0., min(1., float(base[1] - base[0]) / separation))
        q = base + factor * shift
        if q[0] > q[1]:
            # Numerical roundoff only, with the safer exact direct fallback.
            factor = 0.; q = base.copy()
    return q, factor


def tail_constrained(base, candidate, y, cfg, kind):
    if kind not in TAIL_METHODS:
        raise ValueError('unknown registered tail method')
    base, candidate, y = np.asarray(base), np.asarray(candidate), np.asarray(y)
    if base.shape != candidate.shape or base.shape != (len(y), 2):
        raise ValueError('interval shape mismatch')
    if not np.isfinite(base).all() or not np.isfinite(candidate).all():
        raise ValueError('nonfinite issued endpoint')
    proposal = candidate.copy()
    if kind == 'tail_outward':
        proposal[:, 0] = np.minimum(proposal[:, 0], base[:, 0])
        proposal[:, 1] = np.maximum(proposal[:, 1], base[:, 1])
    if kind == 'tail_lower_only':
        proposal[:, 1] = base[:, 1]
    n = len(y); output = base.copy(); fractions = np.zeros((n, 2))
    projection = np.ones(n); latest = np.full(n, -1, int); count = np.zeros(n, int)
    history, updates, log = [], [], []
    current = np.zeros(2); last_refit = -10**9
    delay = cfg['release_lags'][-1]; warm = cfg['warmup_origins']
    for t in range(n):
        i = t - delay
        if i >= warm and np.isfinite(y[i]):
            history.append(i); updates.append((t, i, i + delay))
        latest[t] = history[-1] if history else -1
        count[t] = len(history)
        eligible = t >= warm + cfg['exclude_initial_scored'] and len(history) >= cfg['tail_minimum']
        if eligible and t - last_refit >= cfg['tail_refit_hours']:
            for endpoint in range(2):
                fraction, diag = constrained_fraction(base, proposal, y, history, endpoint, cfg)
                if endpoint == 1 and kind == 'tail_lower_only':
                    fraction = 0.
                current[endpoint] = fraction
                log.append(dict(clock=t, endpoint=endpoint, latest_matured_issue=history[-1],
                    earliest_matured_issue=history[max(0, len(history) - max(cfg['tail_windows']))],
                    n_matured=len(history), fraction=fraction, **diag))
            last_refit = t
        if eligible:
            output[t], projection[t] = repair_crossing(base[t], current * (proposal[t] - base[t]))
            fractions[t] = current * projection[t]
    if np.any(fractions < 0.) or np.any(fractions > cfg['tail_maximum_fraction'] + 1e-12):
        raise AssertionError('direct fraction violated')
    if np.any(output[:, 0] > output[:, 1]) or not np.isfinite(output).all():
        raise AssertionError('invalid issued interval')
    return dict(bounds=output, endpoint_fractions=fractions, proposal=proposal,
        updates=np.asarray(updates, dtype=int).reshape(-1, 3), latest_matured_issue=latest,
        matured_count=count, projection=projection, gate_log=log)
