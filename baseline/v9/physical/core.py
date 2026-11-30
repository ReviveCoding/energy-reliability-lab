"""PhysicalTwin v9: pre-outcome correlated Gaussian certificates.

The Monte Carlo order statistic is a one-sided probability tolerance bound.
Its numerical failure probability is included in the .025 certificate budget.
The guarantee remains conditional on the fixed sampled menu, fits and known
Gaussian pair noise; it is not a continuous-population MAE guarantee.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import sys
import numpy as np
from scipy.stats import norm, binom

LAB = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('physical_v9_v8_dependency', LAB/'v8/physical/core.py')
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
v5, ref, legacy = old.v5, old.ref, old.legacy
frozen_physics, fit_models, concatenate_banks = old.frozen_physics, old.fit_models, old.concatenate_banks
deploy = old.deploy


@dataclass(frozen=True)
class CertificatePlan:
    base: old.AuditPlan
    critical: float
    kind: str
    alpha_statistical: float
    alpha_numerical: float
    simulations: int
    order_index_1based: int
    numerical_tail_bound: float
    covariance: np.ndarray
    allocation_selected: str
    planning_objective: float


def covariance(plan, sigma):
    """Exact covariance of estimated contrast moments under the noise model."""
    if sigma <= 0:
        raise ValueError('Positive known pair noise required')
    a = sigma*plan.weights[:, None]*plan.directions/np.sqrt(plan.counts[:, None])
    return a.T @ a


def tolerance_index(simulations, alpha_statistical, beta):
    if not isinstance(simulations, (int, np.integer)) or simulations < 2:
        raise ValueError('At least two independent simulations required')
    if not 0 < alpha_statistical < .5 or not 0 < beta < .5:
        raise ValueError('Invalid probability budgets')
    p = 1-alpha_statistical
    # P[F(M_(k)) < p] = P[Bin(N,p) >= k]. Choose the smallest valid k.
    k = int(binom.ppf(1-beta, simulations, p))+1
    while k <= simulations and binom.sf(k-1, simulations, p) > beta:
        k += 1
    while k > 1 and binom.sf(k-2, simulations, p) <= beta:
        k -= 1
    if k > simulations:
        raise ValueError('Insufficient simulations for the numerical budget')
    return k, float(binom.sf(k-1, simulations, p))


def standardized_loadings(plan, sigma):
    a = sigma*plan.weights[:, None]*plan.directions/np.sqrt(plan.counts[:, None])
    se = np.sqrt(np.sum(a*a, axis=0))
    return np.divide(a, se, out=np.zeros_like(a), where=se > 0), se


def joint_critical(plan, sigma, generator, simulations=65536, beta=1e-4):
    alpha = plan.alpha_family
    stat_alpha = alpha-beta
    if not 0 < beta < alpha:
        raise ValueError('Numerical failure must be charged to total alpha')
    k, tail = tolerance_index(simulations, stat_alpha, beta)
    loadings, se = standardized_loadings(plan, sigma)
    active = se > 0
    if active.sum() <= 1:
        # An exact univariate quantile needs no numerical failure budget.
        return float(norm.ppf(1-alpha)), alpha, 0., 0, 0, 0.
    maxima = np.empty(simulations)
    for start in range(0, simulations, 8192):
        n = min(8192, simulations-start)
        z = generator.normal(size=(n, len(plan.weights))) @ loadings[:, active]
        maxima[start:start+n] = np.max(z, axis=1)
    critical = float(np.partition(maxima, k-1)[k-1])+1e-10
    return critical, stat_alpha, beta, simulations, k, tail


def allocation_candidates(reference, predictions, names, weights, sigma, total, alpha):
    """Six pre-outcome allocation proposals, not a global allocation optimizer."""
    uniform = old.make_plan(reference, predictions, names, weights, sigma, total, alpha, 'uniform')
    d = uniform.directions
    options = {'uniform': uniform.counts,
               'normalized_contrast_sum': v5.allocate(weights, d, sigma, total, 'trace')}
    for k, name in enumerate(names):
        options['contrast_'+name] = v5.allocate(weights, d[:, k:k+1], sigma, total, 'contrast')
    seen, result = set(), []
    for name, counts in options.items():
        key = tuple(int(x) for x in counts)
        if key in seen:
            continue
        seen.add(key)
        p = old.AuditPlan(uniform.reference, uniform.directions, uniform.weights,
                         old.immutable(counts, int), uniform.candidate_names,
                         uniform.alpha_family, name, uniform.certificate_tests)
        result.append((name, p))
    return result


def make_plan(reference, predictions, names, weights, sigma, total, alpha,
              allocation, certificate, generator, simulations=65536, beta=1e-4,
              planning_generator=None):
    selected, objective = allocation, float('nan')
    if allocation == 'joint_proposal':
        if planning_generator is None:
            raise ValueError('Independent pre-outcome planning randomness required')
        proposals = allocation_candidates(reference, predictions, names, weights, sigma, total, alpha)
        normals = planning_generator.normal(size=(4096, len(weights)))
        scored = []
        for name, p in proposals:
            a, se = standardized_loadings(p, sigma)
            critical = np.quantile(np.max(normals @ a, axis=1), 1-alpha, method='higher')
            scale = np.sqrt(np.maximum(np.sum(p.weights[:, None]*p.directions**2, axis=0), 1e-20))
            score = float(critical*np.max(se/scale))
            scored.append((score, name, p))
        objective, selected, base = min(scored, key=lambda x:(x[0], x[1]))
    else:
        base = old.make_plan(reference, predictions, names, weights, sigma, total, alpha, allocation)
    cov = covariance(base, sigma)
    cov.setflags(write=False)
    if certificate == 'bonferroni':
        critical = float(norm.ppf(1-alpha/len(names)))
        stat, numerical, n, k, tail = alpha, 0., 0, 0, 0.
    elif certificate == 'joint_gaussian':
        critical, stat, numerical, n, k, tail = joint_critical(base, sigma, generator, simulations, beta)
    else:
        raise ValueError('Unknown certificate')
    return CertificatePlan(base, critical, certificate, stat, numerical, n, k, tail,
                           cov, selected, objective)


def decide(plan, observed_means, margin):
    p = plan.base
    y = np.asarray(observed_means, float)
    if y.shape != p.reference.shape or not np.isfinite(y).all() or margin < 0:
        raise ValueError('Invalid audit inputs')
    second = np.sum(p.weights[:, None]*p.directions**2, axis=0)
    moment = p.directions.T @ (p.weights*(y-p.reference))
    variance = np.diag(plan.covariance)
    adjusted = moment-plan.critical*np.sqrt(variance)
    lam = np.clip(np.divide(adjusted, second, out=np.zeros_like(second), where=second>0), 0, 1)
    estimate = second*lam**2-2*moment*lam
    radius = 2*lam*plan.critical*np.sqrt(variance)
    upper = estimate+radius
    j = int(np.argmin(upper))
    accepted = bool(upper[j] < -margin)
    return dict(second=second, moment=moment, variance=variance, candidate_lambda=lam,
                estimate=estimate, radius=radius, upper=upper, selected_index=j,
                selected_name=p.candidate_names[j], accepted=accepted,
                deployed_lambda=float(lam[j]) if accepted else 0.)
