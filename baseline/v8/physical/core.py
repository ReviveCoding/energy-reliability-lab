"""Fixed-menu Gaussian audits with an actual frozen-physics fallback.

Candidate fitting and audit planning precede independent audit outcomes.
Each candidate is a nonnegative segment from a common reference.  When more
than one segment is considered, Bonferroni covers all segments simultaneously.
No population, arbitrary-shift, or unknown-noise guarantee is asserted.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import sys
import numpy as np
from scipy.stats import norm

V5 = Path(__file__).resolve().parents[2] / 'v5' / 'physical'
_spec = importlib.util.spec_from_file_location('physical_v8_v5_dependency', V5 / 'core.py')
v5 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v5
_spec.loader.exec_module(v5)
ref, legacy = v5.ref, v5.legacy


def immutable(x, dtype=float):
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class AuditPlan:
    reference: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    counts: np.ndarray
    candidate_names: tuple[str, ...]
    alpha_family: float
    allocation: str
    certificate_tests: int


def frozen_physics(box):
    """The original zero residual, represented in the constrained gray basis."""
    a, lo, hi = v5.vertex_constraints(box)
    beta = np.zeros(7)
    slack = float(np.minimum(a @ beta - lo, hi - a @ beta).min())
    if slack < 0:
        raise AssertionError('Original physics is outside the unchanged gray box')
    return v5.Model('gray7', beta, True, slack)


def make_plan(reference, candidates, names, weights, sigma, observations, alpha,
              allocation='adaptive', certificate_tests=None):
    r = np.asarray(reference, dtype=float)
    p = np.asarray(candidates, dtype=float)
    if p.ndim == 1:
        p = p[:, None]
    w = np.asarray(weights, dtype=float)
    if r.ndim != 1 or p.shape[0] != len(r) or w.shape != r.shape:
        raise ValueError('Menu prediction dimensions disagree')
    if len(names) != p.shape[1] or len(set(names)) != len(names) or not len(names):
        raise ValueError('A fixed nonempty uniquely named candidate family is required')
    if not 0 < alpha < .5 or sigma <= 0 or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError('Invalid known-noise audit design')
    if not all(np.isfinite(x).all() for x in (r, p, w)):
        raise ValueError('Finite predictions are required')
    d = p - r[:, None]
    tests = p.shape[1] if certificate_tests is None else certificate_tests
    if not isinstance(tests, (int, np.integer)) or tests < p.shape[1]:
        raise ValueError('Multiplicity denominator must cover every candidate')
    if allocation == 'uniform':
        counts = v5.allocate(w, d, sigma, observations, 'uniform')
    elif allocation == 'adaptive':
        allocation = 'contrast' if p.shape[1] == 1 else 'normalized_contrast_sum'
        counts = v5.allocate(w, d, sigma, observations,
                             'contrast' if p.shape[1] == 1 else 'trace')
    else:
        raise ValueError('Unknown pre-outcome allocation')
    return AuditPlan(immutable(r), immutable(d), immutable(w), immutable(counts, int),
                     tuple(names), float(alpha), allocation, int(tests))


def decide(plan, observed_means, sigma, margin):
    """One-sided bounds hold for every lambda in every fixed segment.

    The common audit labels may select the segment and lambda because the
    simultaneous event uses alpha / K for all K candidate segments.  No new
    candidate, allocation, or model fit is created from these audit labels.
    """
    y = np.asarray(observed_means, dtype=float)
    if y.shape != plan.reference.shape or not np.isfinite(y).all():
        raise ValueError('Finite audit means on the frozen menu are required')
    d, w = plan.directions, plan.weights
    second = np.sum(w[:, None] * d * d, axis=0)
    moment = d.T @ (w * (y - plan.reference))
    variance = np.sum((w*w*sigma*sigma/plan.counts)[:, None] * d*d, axis=0)
    k = d.shape[1]
    critical = float(norm.ppf(1-plan.alpha_family/plan.certificate_tests))
    adjusted = moment-critical*np.sqrt(variance)
    lam = np.divide(adjusted, second, out=np.zeros(k), where=second > 0)
    lam = np.clip(lam, 0, 1)
    estimate = second*lam*lam-2*moment*lam
    se = 2*lam*np.sqrt(variance)
    radius = critical*se
    upper = estimate+radius
    selected = int(np.argmin(upper))
    accepted = bool(upper[selected] < -margin)
    return {'second': second, 'moment': moment, 'variance': variance,
            'candidate_lambda': lam, 'estimate': estimate, 'standard_error': se,
            'radius': radius, 'upper': upper, 'critical': critical,
            'alpha_per_candidate': plan.alpha_family/plan.certificate_tests, 'family_size': k,
            'certificate_tests': plan.certificate_tests,
            'selected_index': selected, 'selected_name': plan.candidate_names[selected],
            'accepted': accepted, 'deployed_lambda': float(lam[selected]) if accepted else 0.}


def deploy(reference, candidates, decision, box):
    j = decision['selected_index']
    return v5.mix_models(reference, [candidates[j]], [decision['deployed_lambda']], box)


def concatenate_banks(*banks):
    return ref.PairBank(*(np.concatenate([getattr(b, field) for b in banks], axis=0)
                          for field in ('s0', 'temperature', 'u0', 'u1')))


def fit_models(bank, outcomes, sigma, box, area_penalty=4., cd_penalty=4.):
    """Learner API has no mechanism, degradation flag, or audit outcomes."""
    z = v5.response(bank)
    return {kind: v5.fit_gray(z, outcomes, sigma, kind, box, True, area_penalty, cd_penalty)
            for kind in ('gray4', 'gray7')}
