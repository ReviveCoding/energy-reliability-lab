"""Direct-anchored aggregation of genuinely issued, delayed interval experts."""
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
_spec = importlib.util.spec_from_file_location('twin_v12_frozen_v14', ROOT / 'baseline/v12/twinresolve/methods.py')
v12 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v12
_spec.loader.exec_module(v12)
oldcore, v11, future9, v4 = v12.oldcore, v12.v11, v12.future9, v12.v4
EXPERT_NAMES = ('latent_direct', 'v12_common', 'lower_only', 'upper_only')
PRIOR = np.array([.7, .1, .1, .1])


def interval_score(y, bounds, alpha=.2):
    y, q = np.asarray(y), np.asarray(bounds)
    return q[..., 1] - q[..., 0] + (2 / alpha) * (np.maximum(q[..., 0] - y, 0) + np.maximum(y - q[..., 1], 0))


def normalize(log_weights):
    w = np.exp(log_weights - np.max(log_weights))
    return w / w.sum()


def fit_parameters(cal, cfg):
    p, log = oldcore.fit_latent(cal, cfg['latent_maxiter'])
    return {'latent': p}, [log]


def frozen_experts(cal, y, scale, centers, releases, cr, cfg, params=None):
    """Subset extraction, with no replacement of the frozen v12 algorithms."""
    if params is None:
        params, fits = fit_parameters(cal, cfg)
    else:
        fits = []
    pred, _, timing = oldcore.distributions(cal, cr, y, releases, cfg, params)
    center = np.zeros(len(y)) if centers is None else np.asarray(centers)
    support = np.full(len(y), -np.inf) if centers is None else np.zeros(len(y))
    standardized_support = support if centers is None else -center / scale
    q = v11.issued_base(pred['latent'], cfg['alpha'], standardized_support)
    qn = q * scale + center[:, None]
    yn = y * scale + center
    sd = pred['latent'][:, 1] * scale
    z = v11.feature_matrix(pred['latent'], releases, cal, cfg)
    settled_cfg = dict(cfg, warmup_origins=cfg['warmup_origins'] + cfg['exclude_initial_scored'])
    penalty = .1 * max(float(np.nanstd(cal)) * scale, 1e-6)
    bounds, optim, gates, gate_weights = {'latent_direct': qn}, [], [], {}
    for kind in ('global', 'conditional'):
        fitted, diag = v11.online_offsets(qn, sd, z, yn, support, settled_cfg, penalty, kind == 'conditional')
        guarded, chosen, log = v12.gate_online(qn, fitted, yn, support, cfg, 0.)
        name = 'v12_common' if kind == 'global' else 'v12_conditional'
        bounds[name] = guarded
        bounds['settled_' + kind] = fitted
        optim.extend(dict(method=name, **r) for r in diag)
        gates.extend(dict(method=name, **r) for r in log)
        gate_weights[name] = chosen
    bounds['lower_only'] = np.column_stack([np.minimum(bounds['v12_common'][:, 0], qn[:, 1]), qn[:, 1]])
    bounds['upper_only'] = np.column_stack([qn[:, 0], np.maximum(bounds['v12_common'][:, 1], qn[:, 0])])
    bank = np.stack([bounds[name] for name in EXPERT_NAMES], axis=1)
    assert np.isfinite(bank).all() and np.all(bank[..., 0] <= bank[..., 1])
    if centers is not None:
        assert np.min(bank) >= -1e-10
    return dict(bounds=bounds, bank=bank, y_native=yn, center=center, pred=pred['latent'], timing=timing,
                optim=optim, gates=gates, gate_weights=gate_weights, fits=fits)


def delayed_aggregate(bank, y, releases, cfg, eta, kind, reference_scale, clipped=True):
    """Final-only state updates; temporary hints contain only arrived releases.

    The arrays are simulator inputs. Reads of final values occur only at i+24,
    and reads of provisional values only at their recorded release clocks.
    """
    bank, y, releases = np.asarray(bank), np.asarray(y), np.asarray(releases)
    n, experts, endpoints = bank.shape
    assert (experts, endpoints) == (4, 2)
    assert kind in ('ew', 'fixed_share', 'optimistic')
    assert np.isfinite(bank).all() and np.all(bank[..., 0] <= bank[..., 1])
    scale = max(float(reference_scale), 1e-6)
    floor, share = cfg['direct_floor'], (0. if kind == 'ew' else cfg['fixed_share'])
    delay, warm = cfg['release_lags'][-1], cfg['warmup_origins']
    logw = np.log(PRIOR)
    output, weights = np.empty((n, 2)), np.empty((n, 4))
    updates, hints = [], {}
    max_hint_issue, max_hint_stage, n_hints = np.full(n, -1), np.full(n, -1), np.zeros(n, int)
    persistent = np.empty((n, 4))
    for t in range(n):
        i = t - delay
        # A missing final still closes its pending release slot.
        if i >= warm:
            hints.pop(i, None)
            if np.isfinite(y[i]):
                loss = interval_score(y[i], bank[i], cfg['alpha']) / scale
                used = np.minimum(loss, cfg['update_clip']) if clipped else loss
                w = normalize(logw - eta * used)
                if share:
                    w = (1 - share) * w + share * PRIOR
                logw = np.log(np.maximum(w, np.finfo(float).tiny))
                updates.append((t, i, i + delay))
        if kind == 'optimistic':
            for stage, lag in enumerate(cfg['release_lags'][:-1]):
                i = t - lag
                if i >= warm and np.isfinite(releases[i, stage]):
                    h = interval_score(releases[i, stage], bank[i], cfg['alpha']) / scale
                    hints[i] = (np.minimum(h, cfg['update_clip']) if clipped else h, stage)
            # Newer stages replace earlier stages for an issued interval.
            if hints:
                hint = np.sum([r[0] for r in hints.values()], axis=0)
                served = normalize(logw - eta * hint)
                max_hint_issue[t] = max(hints)
                max_hint_stage[t] = max(r[1] for r in hints.values())
                n_hints[t] = len(hints)
            else:
                served = normalize(logw)
        else:
            served = normalize(logw)
        persistent[t] = normalize(logw)
        served = (1 - floor) * served
        served[0] += floor
        weights[t] = served
        output[t] = served @ bank[t]
    assert np.all(weights[:, 0] >= floor - 1e-14)
    assert np.allclose(weights.sum(axis=1), 1.)
    assert np.all(output[:, 0] <= output[:, 1] + 1e-12)
    return dict(bounds=output, weights=weights, persistent=persistent,
                updates=np.asarray(updates, dtype=int).reshape(-1, 3),
                max_hint_issue=max_hint_issue, max_hint_stage=max_hint_stage, n_hints=n_hints)


def native_metrics(y, q, alpha=.2):
    valid = np.isfinite(y)
    yy, qq = np.asarray(y)[valid], np.asarray(q)[valid]
    n = int(valid.sum())
    if not n:
        return dict(mean_interval_score=np.nan, mean_width=np.nan, lower_tail_penalty=np.nan,
                    upper_tail_penalty=np.nan, coverage=np.nan, absolute_coverage_error=np.nan,
                    n_observed=0, n_calendar_origins=len(y), n_missing_targets=len(y))
    lower = float((2 / alpha) * np.maximum(qq[:, 0] - yy, 0).mean())
    upper = float((2 / alpha) * np.maximum(yy - qq[:, 1], 0).mean())
    width = float((qq[:, 1] - qq[:, 0]).mean())
    coverage = float(((qq[:, 0] <= yy) & (yy <= qq[:, 1])).mean())
    return dict(mean_interval_score=width + lower + upper, mean_width=width,
                lower_tail_penalty=lower, upper_tail_penalty=upper, coverage=coverage,
                absolute_coverage_error=abs(coverage - (1 - alpha)), n_observed=n,
                n_calendar_origins=len(y), n_missing_targets=int((~valid).sum()))


def recovery_time(weights, shock_clock, threshold=.7, run=24):
    above = weights[shock_clock:, 0] >= threshold
    if len(above) < run:
        return -1
    hit = np.flatnonzero(np.convolve(above.astype(int), np.ones(run, int), 'valid') == run)
    return int(hit[0]) if len(hit) else -1
