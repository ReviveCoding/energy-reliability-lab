"""TwinResolve-Interval v12: delayed prequential control of interval corrections.

The old predictor and native-unit offset learner are imported read-only.
The new gate is an empirical decision rule, not a coverage or regret theorem.
Every score used by the gate belongs to a forecast stored at its original issue.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('twin_v11_frozen_for_v12', ROOT / 'v11/twinresolve/methods.py')
v11 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v11
spec.loader.exec_module(v11)
oldcore, olddata, future9, v4 = v11.oldcore, v11.olddata, v11.future9, v11.v4
metrics = v11.metrics


def interval_scores(y, q, alpha=.2):
    y = np.asarray(y)
    q = np.asarray(q)
    return q[..., 1] - q[..., 0] + (2 / alpha) * (
        np.maximum(q[..., 0] - y, 0) + np.maximum(y - q[..., 1], 0))


def gate_online(base, candidate, y, support, cfg, se_multiplier):
    """Select a common endpoint shrinkage using only matured issued losses.

    Fast and slow histories consist of the last 48/144 valid matured issues.
    Block means use 24 successive valid issues. Their SE is a heuristic that
    is never labelled an independent-time confidence bound.
    """
    n = len(y)
    strengths = np.asarray(cfg['gate_strengths'], float)
    assert strengths[0] == 0 and np.all((strengths >= 0) & (strengths <= 1))
    pools = base[:, None, :] + strengths[None, :, None] * (candidate - base)[:, None, :]
    pools = np.sort(np.maximum(pools, support[:, None, None]), axis=2)
    out = base.copy()
    chosen = np.zeros(n)
    history = []
    log = []
    delay = cfg['release_lags'][-1]
    start = cfg['warmup_origins'] + cfg['exclude_initial_scored'] + cfg['calibration_minimum'] - 1 + delay
    for t in range(n):
        i = t - delay
        if i >= start and np.isfinite(y[i]):
            history.append(i)
        utility = np.zeros(len(strengths))
        valid = len(history) >= cfg['gate_minimum']
        if valid:
            utility[1:] = np.inf
            for window in cfg['gate_windows']:
                ix = np.asarray(history[-window:], int)
                used = len(ix) // cfg['gate_block_size'] * cfg['gate_block_size']
                ix = ix[-used:]
                assert ix.max() + delay <= t
                base_loss = interval_scores(y[ix], base[ix], cfg['alpha'])
                for j in range(1, len(strengths)):
                    gain = base_loss - interval_scores(y[ix], pools[ix, j], cfg['alpha'])
                    blocks = gain.reshape(-1, cfg['gate_block_size']).mean(1)
                    se = blocks.std(ddof=1) / np.sqrt(len(blocks))
                    net = blocks.mean() - se_multiplier * se - cfg['gate_margin_fraction'] * base_loss.mean()
                    utility[j] = min(utility[j], float(net))
            j = int(np.argmax(utility))
            out[t] = pools[t, j]
            chosen[t] = strengths[j]
        if t >= cfg['warmup_origins'] and (t % 24 == 0 or (t and chosen[t] != chosen[t - 1])):
            log.append(dict(clock=t, latest_matured_issue=int(history[-1]) if history else -1,
                earliest_matured_issue=int(history[max(0, len(history) - max(cfg['gate_windows']))]) if history else -1,
                n_matured=len(history), strength=float(chosen[t]),
                utility_max=float(np.max(utility)) if valid else 0., se_multiplier=float(se_multiplier)))
    return out, chosen, log


def compute_case(cal, y, scale, centers, releases, cr, cfg, gate_multipliers, params=None):
    inherited = {
        'v11_global002': {'kind': 'global', 'penalty_rate': .02},
        'global01': {'kind': 'global', 'penalty_rate': .1},
        'conditional01': {'kind': 'conditional', 'penalty_rate': .1},
    }
    bounds, pred, optim, fits = v11.compute_case(cal, y, scale, centers, releases, cr, cfg, inherited, params)
    center = np.zeros(len(y)) if centers is None else np.asarray(centers)
    yn = y * scale + center
    qn = bounds['latent_direct'] * scale + center[:, None]
    sn = pred['latent'][:, 1] * scale
    support = np.full(len(y), -np.inf) if centers is None else np.zeros(len(y))
    z = v11.feature_matrix(pred['latent'], releases, cal, cfg)
    # Exclude a predeclared initial transient from calibration training labels.
    settled_cfg = dict(cfg)
    settled_cfg['warmup_origins'] = cfg['warmup_origins'] + cfg['exclude_initial_scored']
    penalty = .1 * max(float(np.nanstd(cal)) * scale, 1e-6)
    gates, weights = [], {}
    for kind in ('global', 'conditional'):
        fitted, diag = v11.online_offsets(qn, sn, z, yn, support, settled_cfg, penalty, kind == 'conditional')
        name = 'settled_' + kind
        bounds[name] = (fitted - center[:, None]) / scale
        optim.extend(dict(method=name, penalty_native=penalty, **row) for row in diag)
        for c in gate_multipliers:
            method = 'guard_' + kind + '_c' + str(c).replace('.', 'p')
            guarded, chosen, log = gate_online(qn, fitted, yn, support, cfg, c)
            bounds[method] = (guarded - center[:, None]) / scale
            weights[method] = chosen
            gates.extend(dict(method=method, **row) for row in log)
    for q in bounds.values():
        assert np.isfinite(q).all() and np.all(q[:, 0] <= q[:, 1])
        if centers is not None:
            assert np.min(q * scale + center[:, None]) >= -1e-10
    return bounds, pred, optim, fits, gates, weights
