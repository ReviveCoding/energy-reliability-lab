"""Unknown-scale audits for fixed physical-response correction segments.

The pooled studentized family uses Gaussian, homoscedastic, independent noise.
The replicate-contrast family allows arbitrary covariance within an independent
Gaussian replication block. Neither contract certifies population MAE.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm, t

LAB = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('physical_v10_frozen_v9', LAB/'v9/physical/core.py')
old = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = old
_spec.loader.exec_module(old)
v5, ref, legacy = old.v5, old.ref, old.legacy
fit_models, frozen_physics, concatenate_banks = old.fit_models, old.frozen_physics, old.concatenate_banks
immutable = old.old.immutable


@dataclass(frozen=True)
class Plan:
    reference: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    counts: np.ndarray
    names: tuple[str, ...]
    method: str
    critical: float
    df: int
    alpha: float
    numerical_alpha: float
    quantile_draws: int
    order_index: int
    numerical_failure_bound: float
    nominal_sigma: float
    covariance_unit: np.ndarray


def covariance_unit(weights, directions, counts):
    a = weights[:, None]*directions/np.sqrt(counts[:, None])
    return a.T @ a


def allocation(weights, directions, total=36, minimum=2, uniform=False):
    """Outcome-free normalized-contrast allocation with required repeats."""
    m = len(weights)
    if total < minimum*m or minimum < 1:
        raise ValueError('Insufficient observations for required replications')
    n = np.full(m, minimum, dtype=int)
    second = np.sum(weights[:, None]*directions**2, axis=0)
    scale = np.sqrt(np.maximum(second, 1e-30))
    coeff = weights**2*np.sum((directions/scale)**2, axis=1)
    for _ in range(total-int(n.sum())):
        i = int(np.argmin(n)) if uniform else int(np.argmax(coeff/(n*(n+1))))
        n[i] += 1
    return n


def max_critical(weights, directions, counts, generator, alpha=.025,
                 simulations=65536, beta=.0001, df=None):
    """Independent Monte Carlo probability tolerance bound, including beta."""
    a = weights[:, None]*directions/np.sqrt(counts[:, None])
    se = np.sqrt(np.sum(a*a, axis=0))
    active = se > 0
    if active.sum() == 0:
        return 0., 0, 0, 0., 0.
    if active.sum() == 1:
        c = norm.ppf(1-alpha) if df is None else t.ppf(1-alpha, df)
        return float(c), 0, 0, 0., 0.
    load = a[:, active]/se[active]
    k, tail = old.tolerance_index(simulations, alpha-beta, beta)
    maxima = np.empty(simulations)
    for start in range(0, simulations, 8192):
        length = min(8192, simulations-start)
        values = generator.normal(size=(length, len(weights))) @ load
        if df is not None:
            values /= np.sqrt(generator.chisquare(df, size=length)/df)[:, None]
        maxima[start:start+length] = values.max(axis=1)
    c = float(np.partition(maxima, k-1)[k-1])+1e-10
    return c, simulations, k, tail, beta


def make_plan(reference, predictions, names, method, generator, total=36,
              alpha=.025, simulations=65536, beta=.0001, nominal_sigma=.04):
    reference = np.asarray(reference, float)
    predictions = np.asarray(predictions, float)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    if predictions.shape[0] != len(reference) or predictions.shape[1] != len(names):
        raise ValueError('Candidate dimensions disagree')
    if len(names) != len(set(names)) or not names:
        raise ValueError('Unique nonempty candidate names required')
    if not np.isfinite(predictions).all() or not np.isfinite(reference).all():
        raise ValueError('Finite pre-audit candidates required')
    d = predictions-reference[:, None]
    w = np.full(len(reference), 1/len(reference))
    if method == 'legacy_fixed_gaussian':
        counts = allocation(w, d, total, minimum=1)
    elif method == 'block_t':
        counts = allocation(w, d, total, minimum=2, uniform=True)
        if len(set(counts)) != 1:
            raise ValueError('Block contrasts require a balanced replication matrix')
    else:
        counts = allocation(w, d, total, minimum=2)
    df = int(counts.sum()-len(counts))
    draws = index = 0
    tail = numerical = 0.
    if method in ('joint_t', 'target_joint_t'):
        c, draws, index, tail, numerical = max_critical(w,d,counts,generator,alpha,simulations,beta,df)
    elif method == 'bonferroni_t':
        c = float(t.ppf(1-alpha/len(names),df))
    elif method == 'block_t':
        df = int(counts[0]-1)
        c = float(t.ppf(1-alpha/len(names),df))
    elif method in ('legacy_fixed_gaussian','repeat_fixed_gaussian','plugin_gaussian','oracle_repeat_gaussian'):
        c, draws, index, tail, numerical = max_critical(w,d,counts,generator,alpha,simulations,beta)
    else:
        raise ValueError('Unknown method: '+method)
    return Plan(immutable(reference),immutable(d),immutable(w),immutable(counts,int),
                tuple(names),method,float(c),df,float(alpha),numerical,draws,index,tail,
                float(nominal_sigma),immutable(covariance_unit(w,d,counts)))


def audit_statistics(plan, observations, oracle_sigma=None):
    """Only observed responses and a pre-outcome plan enter deployed decisions."""
    observations = np.asarray(observations,float)
    if observations.ndim != 2 or observations.shape[0] != len(plan.reference):
        raise ValueError('Audit response dimensions disagree')
    if observations.shape[1] < int(plan.counts.max()):
        raise ValueError('Missing purchased replications')
    means = np.array([observations[i,:n].mean() for i,n in enumerate(plan.counts)])
    used = np.concatenate([observations[i,:n] for i,n in enumerate(plan.counts)])
    if not np.isfinite(used).all():
        raise ValueError('Nonfinite purchased observations')
    moment = plan.directions.T@(plan.weights*(means-plan.reference))
    residual_ss = sum(float(np.sum((observations[i,:n]-means[i])**2)) for i,n in enumerate(plan.counts))
    pooled_df = int(plan.counts.sum()-len(plan.counts))
    scale2 = residual_ss/pooled_df
    if plan.method == 'block_t':
        b = int(plan.counts[0])
        replicates = (observations[:,:b]-plan.reference[:,None]).T@(plan.weights[:,None]*plan.directions)
        se = replicates.std(axis=0,ddof=1)/np.sqrt(b)
        np.testing.assert_allclose(moment,replicates.mean(axis=0),atol=1e-12)
    elif plan.method in ('legacy_fixed_gaussian','repeat_fixed_gaussian'):
        se = plan.nominal_sigma*np.sqrt(np.diag(plan.covariance_unit))
    elif plan.method == 'oracle_repeat_gaussian':
        if oracle_sigma is None or oracle_sigma <= 0:
            raise ValueError('Evaluation-only known-sigma control requires sigma')
        se = oracle_sigma*np.sqrt(np.diag(plan.covariance_unit))
    else:
        se = np.sqrt(scale2*np.diag(plan.covariance_unit))
    return means,moment,se,float(scale2),pooled_df


def decide(plan, observations, margin=1e-5, oracle_sigma=None):
    means,moment,se,scale2,pooled_df = audit_statistics(plan,observations,oracle_sigma)
    if margin < 0:
        raise ValueError('Negative practical margin')
    second = np.sum(plan.weights[:,None]*plan.directions**2,axis=0)
    lower = moment-plan.critical*se
    lam = np.clip(np.divide(lower,second,out=np.zeros_like(lower),where=second>0),0,1)
    upper = second*lam**2-2*lower*lam
    selected = int(np.argmin(upper))
    accepted = bool(upper[selected] < -margin)
    return dict(moment=moment,standard_error=se,second=second,moment_lower=lower,
                candidate_lambda=lam,upper=upper,selected_index=selected,
                selected_name=plan.names[selected],accepted=accepted,
                deployed_lambda=float(lam[selected]) if accepted else 0.,
                estimated_sigma=float(np.sqrt(scale2)),pooled_df=pooled_df,
                observed_means=means)


def deploy(reference,candidates,decision,box):
    return v5.mix_models(reference,[candidates[decision['selected_index']]],
                         [decision['deployed_lambda']],box)


def gaussian_noise(generator, mode, m, repeats, nominal=.04):
    """Simulator only. Mode and realized covariance never enter deployed APIs."""
    z = generator.normal(size=(m,repeats))
    if mode == 'gaussian_nominal':
        return nominal*z
    if mode == 'gaussian_scale150':
        return 1.5*nominal*z
    scale = np.linspace(.5,1.5,m)
    if mode == 'gaussian_heteroscedastic':
        return nominal*scale[:,None]*z
    if mode == 'gaussian_correlated':
        shared = generator.normal(size=repeats)
        return nominal*scale[:,None]*(np.sqrt(.6)*shared[None,:]+np.sqrt(.4)*z)
    if mode == 'student_t4_stress':
        return nominal*generator.standard_t(4,size=(m,repeats))/np.sqrt(2)
    raise ValueError('Unknown simulation noise mode')


def contract_valid(method, mode):
    if method == 'block_t':
        return mode.startswith('gaussian_')
    if method in ('joint_t','target_joint_t','bonferroni_t','oracle_repeat_gaussian'):
        return mode in ('gaussian_nominal','gaussian_scale150')
    if method in ('legacy_fixed_gaussian','repeat_fixed_gaussian'):
        return mode == 'gaussian_nominal'
    return False
