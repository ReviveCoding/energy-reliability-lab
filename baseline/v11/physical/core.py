"""Cost-matched PhysicalTwin v11 candidates; frozen v10 audit contracts."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import LinearConstraint, minimize

LAB = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location('physical_v11_frozen_v10', LAB/'v10/physical/core.py')
old = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = old
_spec.loader.exec_module(old)
v5, ref, legacy = old.v5, old.ref, old.legacy
fit_models, frozen_physics = old.fit_models, old.frozen_physics
concatenate_banks, make_plan, decide = old.concatenate_banks, old.make_plan, old.decide
deploy, gaussian_noise, contract_valid = old.deploy, old.gaussian_noise, old.contract_valid


def fit_source_prior(source_bank, source_outcomes, target_bank, target_outcomes,
                     sigma, box, strength):
    """Target loss plus weak source-centered quadratic penalty, before audits.

    Source72 is charged even at strength=0 for the equal-information ablation.
    The zero arm is exactly the frozen target-only learner, not a refit variant.
    No mechanism label, test outcomes or audit response enters this API.
    """
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('Prior strength must be finite and nonnegative')
    if strength == 0:
        return fit_models(target_bank, target_outcomes, sigma, box)
    fitted_source = fit_models(source_bank, source_outcomes, sigma, box)
    zs, zt = v5.response(source_bank), v5.response(target_bank)
    output = {}
    for kind in ('gray4', 'gray7'):
        ix = np.array(v5.COLUMNS[kind]); xs, xt = zs[:, ix], zt[:, ix]
        prior = strength*len(zt)*(xs.T@xs)/len(zs)
        center = fitted_source[kind].coefficients[ix]
        penalty = np.array([1.,1.,1.,4.,1.,1.,4.])[ix]
        h = xt.T@xt + sigma**2*np.diag(penalty) + prior
        g = xt.T@np.asarray(target_outcomes) + prior@center
        beta = np.linalg.solve(h,g)
        a,lo,hi = v5.vertex_constraints(box); a=a[:,ix]
        slack = float(np.minimum(a@beta-lo,hi-a@beta).min())
        if slack < -1e-12:
            scale = max(float(np.linalg.norm(h,ord=2)),float(np.linalg.norm(g)),1.)
            result = minimize(lambda b:(.5*b@h@b-g@b)/scale,center.copy(),
                jac=lambda b:(h@b-g)/scale,method='SLSQP',
                constraints=[LinearConstraint(a,lo,hi)],options={'ftol':1e-12,'maxiter':400})
            beta=result.x; slack=float(np.minimum(a@beta-lo,hi-a@beta).min())
            if not result.success or slack < -1e-8:
                raise RuntimeError(f'Source prior fit failed: {result.message}; slack={slack}')
        full=np.zeros(7);full[ix]=beta
        output[kind]=v5.Model(kind,full,True,slack)
    return output


def candidate_family(full, prefix, label):
    return ([full['gray4'],full['gray7'],prefix['gray4'],prefix['gray7']],
            [label+'_gray4',label+'_gray7','target36_gray4','target36_gray7'])


def cost(source, target, audit):
    values=tuple(int(v) for v in (source,target,audit))
    if any(v<0 for v in values): raise ValueError('Negative acquisition cost')
    return dict(n_source_fit_pairs=values[0],n_target_fit_pairs=values[1],
                n_target_audit_pairs=values[2],n_observed_pairs=sum(values),
                n_physical_rollouts=2*sum(values))
