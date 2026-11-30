"""Positive-direction Gaussian certificates and fixed-menu budget experiments.

All guarantees are conditional on independent, already fixed repairs, menu points,
replication allocations, and known independent Gaussian pair noise.  Neither the
optimizer nor the confidence bound receives a mechanism/degradation identifier.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2, norm

V5 = Path(__file__).resolve().parents[2] / 'v5' / 'physical'
_spec = importlib.util.spec_from_file_location('physical_v5_reference', V5 / 'core.py')
v5 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v5
_spec.loader.exec_module(v5)
ref, legacy = v5.ref, v5.legacy


@dataclass(frozen=True)
class Plan:
    reference: np.ndarray
    directions: np.ndarray
    counts: np.ndarray
    weights: np.ndarray
    method: str
    allocation: str


def immutable(a, dtype=float):
    a = np.array(a, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def make_plan(reference, directions, weights, sigma, observations, method):
    """Uses only fixed fitted predictions and known design quantities."""
    directions = np.asarray(directions, dtype=float)
    if directions.ndim == 1:
        directions = directions[:, None]
    if method.startswith('direction2'):
        if directions.shape[1] != 2:
            raise ValueError('Two fixed directions required')
        selected = directions
    else:
        selected = directions[:, -1:]
    allocation = 'trace' if '_trace_' in method else 'contrast' if method.endswith('_contrast') else 'uniform'
    counts = v5.allocate(weights, selected, sigma, observations, allocation)
    return Plan(immutable(reference), immutable(selected), immutable(counts, int),
                immutable(weights), method, allocation)


def moments(plan, means, sigma, alpha, one_sided=False):
    d, w, r = plan.directions, plan.weights, plan.reference
    means = np.asarray(means, dtype=float)
    if means.shape != r.shape or not np.isfinite(means).all():
        raise ValueError('Finite independent menu means required')
    dimension = d.shape[1]
    if one_sided and dimension != 1:
        raise ValueError('One-sided scalar certificate requires one nonnegative direction')
    second = d.T @ (w[:, None] * d)
    mean = d.T @ (w * (means - r))
    covariance = d.T @ ((w ** 2 * sigma ** 2 / plan.counts)[:, None] * d)
    # Full prespecified direction dimension is conservative under rank deficiency.
    # No small positive eigenvalue is dropped to reduce the critical value.
    critical = float(norm.ppf(1 - alpha)) if one_sided else float(np.sqrt(chi2.ppf(1 - alpha, dimension)))
    eig = np.linalg.eigvalsh(covariance)
    return {'second': second, 'mean': mean, 'covariance': covariance,
            'critical': critical, 'critical_df': dimension,
            'confidence_geometry': 'positive_one_sided' if one_sided else 'two_sided_ellipsoid',
            'minimum_eigenvalue': float(eig.min()), 'maximum_eigenvalue': float(eig.max())}


def bound(lam, moment):
    lam = np.asarray(lam, dtype=float)
    estimate = float(lam @ moment['second'] @ lam - 2 * lam @ moment['mean'])
    standard_error = float(2 * np.sqrt(max(lam @ moment['covariance'] @ lam, 0.)))
    radius = moment['critical'] * standard_error
    return {'estimate': estimate, 'upper': estimate + radius,
            'standard_error': standard_error, 'radius': radius,
            'critical': moment['critical'], 'critical_df': moment['critical_df']}


def rank1_minimizer(moment):
    if len(moment['mean']) != 1:
        raise ValueError('Rank-one direction required')
    s, g, v = float(moment['second'][0, 0]), float(moment['mean'][0]), float(moment['covariance'][0, 0])
    adjusted = g - moment['critical'] * np.sqrt(max(v, 0.))
    if s <= 0:
        return np.array([1. if adjusted > 0 else 0.])
    return np.array([np.clip(adjusted / s, 0., 1.)])


def simplex_grid(moment, denominator=20):
    candidates = np.array([(i / denominator, j / denominator)
                           for i in range(denominator + 1) for j in range(denominator + 1 - i)])
    second, g, v, c = (moment[x] for x in ('second', 'mean', 'covariance', 'critical'))
    estimates = np.einsum('ni,ij,nj->n', candidates, second, candidates) - 2 * candidates @ g
    variances = np.maximum(np.einsum('ni,ij,nj->n', candidates, v, candidates), 0.)
    upper = estimates + 2 * c * np.sqrt(variances)
    return candidates[int(np.argmin(upper))].copy()


def continuous_simplex(moment, denominator=20):
    """Convex numerical optimization retaining the frozen grid as a fallback.

    No mathematical claim of exact floating-point optimality is made.  Returning
    the minimum of feasible continuous and grid candidates ensures the evaluated
    bound never exceeds the grid bound, including solver nonconvergence.
    """
    if len(moment['mean']) != 2:
        raise ValueError('Two directions required')
    s, g, v, c = (moment[x] for x in ('second', 'mean', 'covariance', 'critical'))
    grid = simplex_grid(moment, denominator)
    scale = max(float(np.linalg.norm(s, 2)), float(np.linalg.norm(g)),
                float(c * np.sqrt(max(np.linalg.norm(v, 2), 0.))), 1e-16)

    def fun(x):
        return bound(x, moment)['upper'] / scale

    def jac(x):
        vv = float(x @ v @ x)
        gradient = 2 * s @ x - 2 * g
        if vv > 0:
            gradient = gradient + 2 * c * (v @ x) / np.sqrt(vv)
        return gradient / scale

    feasible = [grid.copy(), np.zeros(2)]
    statuses = []
    for start in (grid, np.array([.25, .25])):
        result = minimize(fun, start, jac=jac, method='SLSQP', bounds=((0., 1.), (0., 1.)),
                          constraints=[{'type': 'ineq', 'fun': lambda x: 1. - x.sum(),
                                        'jac': lambda x: -np.ones(2)}],
                          options={'ftol': 1e-12, 'maxiter': 300})
        statuses.append(bool(result.success))
        x = np.asarray(result.x)
        if np.isfinite(x).all() and x.min() >= -1e-10 and x.sum() <= 1 + 1e-10:
            x = np.maximum(x, 0.)
            if x.sum() > 1:
                x /= x.sum()
            feasible.append(x)
    # Exact radial optimizers on both coordinate faces, plus the outer face.
    for j in range(2):
        single = {'second': s[j:j+1, j:j+1], 'mean': g[j:j+1],
                  'covariance': v[j:j+1, j:j+1], 'critical': c}
        x = np.zeros(2)
        x[j] = rank1_minimizer(single)[0]
        feasible.append(x)
    edge = minimize_scalar(lambda a: fun(np.array([a, 1-a])), bounds=(0., 1.),
                           method='bounded', options={'xatol': 1e-13, 'maxiter': 300})
    if edge.success:
        feasible.append(np.array([edge.x, 1-edge.x]))
    best = min(feasible, key=lambda x: bound(x, moment)['upper'])
    grid_upper = bound(grid, moment)['upper']
    best_upper = bound(best, moment)['upper']
    if best_upper > grid_upper + 1e-14 * max(1., abs(grid_upper)):
        raise AssertionError('Numerical optimizer lost its grid comparator')
    return np.array(best, copy=True), {'grid_upper': grid_upper,
        'continuous_minus_grid_upper': best_upper-grid_upper,
        'slsqp_success_count': sum(statuses), 'slsqp_attempts': len(statuses),
        'grid_fallback_selected': bool(np.array_equal(best, grid))}


def decide(plan, means, sigma, alpha, margin, denominator=20):
    one_sided = 'one_sided' in plan.method or plan.method.startswith('frozen')
    moment = moments(plan, means, sigma, alpha, one_sided)
    diagnostics = {'grid_upper': None, 'continuous_minus_grid_upper': None,
                   'slsqp_success_count': None, 'slsqp_attempts': None,
                   'grid_fallback_selected': None}
    if plan.method.startswith('frozen'):
        lam = np.array([1.])
    elif plan.directions.shape[1] == 1:
        lam = rank1_minimizer(moment)
    elif plan.method.endswith('_grid'):
        lam = simplex_grid(moment, denominator)
    elif plan.method.endswith('_continuous'):
        lam, diagnostics = continuous_simplex(moment, denominator)
    else:
        raise ValueError('Unknown prespecified method')
    result = bound(lam, moment)
    result.update(diagnostics)
    result['accepted'] = bool(result['upper'] < -margin)
    result['weights'] = lam
    result['deployed_weights'] = lam.copy() if result['accepted'] else np.zeros_like(lam)
    result['confidence_geometry'] = moment['confidence_geometry']
    result['minimum_eigenvalue'] = moment['minimum_eigenvalue']
    result['maximum_eigenvalue'] = moment['maximum_eigenvalue']
    return result, moment


def confidence_diagnostic(moment, true_g):
    error = moment['mean'] - np.asarray(true_g)
    v = moment['covariance']
    if moment['confidence_geometry'] == 'positive_one_sided':
        radius = moment['critical'] * np.sqrt(max(v[0, 0], 0.))
        return bool(error[0] <= radius + 1e-12), float(error[0] / np.sqrt(v[0, 0])) if v[0, 0] > 0 else None
    # The bound uses full dimension irrespective of this optional diagnostic.
    # Do not report a pseudo-inverse coverage event after numerical rank deletion.
    if np.linalg.eigvalsh(v).min() <= 0 or np.linalg.cond(v) > 1e12:
        return None, None
    statistic = float(error @ np.linalg.solve(v, error))
    return bool(statistic <= moment['critical']**2 + 1e-10), statistic


def model_weights(plan, weights):
    return np.asarray(weights) if plan.directions.shape[1] == 2 else np.r_[0., weights]

