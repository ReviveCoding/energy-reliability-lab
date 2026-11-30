"""Physical v4: small constrained repairs and scoped finite-menu certificates."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import chi2, norm
import legacy_v3 as legacy
import reference_v1 as ref


@dataclass
class Model:
    kind: str
    coefficients: np.ndarray
    constrained: bool = False
    constraint_min_slack: float | None = None


def gray_basis(s0, temperature, u, dimension=4):
    base=legacy.gray_basis(s0,temperature,u)
    return base if dimension==3 else np.concatenate([base,legacy.area(u)[...,None]],axis=-1)


def gray_response(bank, dimension=4):
    return gray_basis(bank.s0,bank.temperature,bank.u1,dimension)[:,-1]-gray_basis(bank.s0,bank.temperature,bank.u0,dimension)[:,-1]


def box_constraints(box, dimension=4):
    """Vertex bounds on affine charge efficiency and inverse discharge efficiency."""
    rows,low,high=[],[],[]
    for tc in ((box['temperature_min']-20)/10,(box['temperature_max']-20)/10):
        for dc in (0.,box['cumulative_discharge_max']):
            rows.append([0.,tc,0.,-dc/10][:dimension])
            low.append(.8-.93); high.append(.98-.93)
        for cc in (0.,box['cumulative_charge_max']):
            rows.append([-1.,0.,-tc,-cc/10][:dimension])
            low.append(1/.98-1/.94); high.append(1/.8-1/.94)
    return np.asarray(rows),np.asarray(low),np.asarray(high)


def fit_gray(z,y,sigma,box,constrained=True,area_penalty=4.):
    dimension=z.shape[1]
    if dimension not in (3,4):raise ValueError('Gray dictionary must have3 or4 columns')
    penalty=np.ones(dimension)
    if dimension==4:penalty[-1]=area_penalty
    h=z.T@z+sigma**2*np.diag(penalty); linear=z.T@y
    if constrained:
        matrix,lo,hi=box_constraints(box,dimension)
        result=minimize(lambda b:.5*b@h@b-linear@b,np.zeros(dimension),
            jac=lambda b:h@b-linear,method='SLSQP',constraints=[LinearConstraint(matrix,lo,hi)],
            options={'ftol':1e-12,'maxiter':300})
        slack=float(np.minimum(matrix@result.x-lo,hi-matrix@result.x).min())
        if not result.success or slack < -1e-8:raise RuntimeError(f'Gray QP failed: {result.message}; slack={slack}')
        weights=result.x
    else:
        weights=np.linalg.solve(h,linear);slack=None
    return Model(f'gray{dimension}',weights.copy(),constrained,slack)


def fit_old(x,y,sigma):
    fitted=legacy.fit_old(x,y,sigma)
    return Model('old',fitted.old_weights)


def fit_area(x,a,y,sigma,gamma,penalty=4.):
    fitted=legacy.fit_area(x,a,y,sigma,gamma,penalty)
    return Model('old_area',np.r_[fitted.old_weights,fitted.area_weight])


def correction(model,s0,temperature,u,nullspace):
    if model.kind.startswith('gray'):
        return gray_basis(s0,temperature,u,len(model.coefficients))@model.coefficients
    x=legacy.old_basis(s0,temperature,u,nullspace)
    if model.kind=='old':return x@model.coefficients
    if model.kind=='old_area':return x@model.coefficients[:-1]+legacy.area(u)*model.coefficients[-1]
    raise ValueError(model.kind)


def prediction(model,bank,nullspace):
    return correction(model,bank.s0,bank.temperature,bank.u1,nullspace)[:,-1]-correction(model,bank.s0,bank.temperature,bank.u0,nullspace)[:,-1]


def evaluate(model,bank,strength,degraded,nullspace):
    truths,preds,increments=[],[],[]
    for u in (bank.u0,bank.u1):
        truth=legacy.teacher(bank.s0,bank.temperature,u,strength,degraded)
        pred=ref.baseline(bank.s0,u)+correction(model,bank.s0,bank.temperature,u,nullspace)
        truths.append(truth);preds.append(pred)
        increments.append(np.diff(np.c_[ref.CAPACITY*bank.s0,pred],axis=1))
    error=preds[1][:,-1]-preds[0][:,-1]-truths[1][:,-1]+truths[0][:,-1]
    pred=np.concatenate(preds);truth=np.concatenate(truths);inc=np.concatenate(increments)
    u=np.concatenate([bank.u0,bank.u1]);lo=ref.DT*(.8*np.maximum(u,0)-np.maximum(-u,0)/.8)
    hi=ref.DT*(.98*np.maximum(u,0)-np.maximum(-u,0)/.98)
    sa,ta,ua,_,_=ref.anchor_system()
    anchors=correction(model,sa,ta,ua,nullspace)
    return {'response_mae_kwh':float(abs(error).mean()),'response_mse_kwh2':float(np.mean(error**2)),
        'trajectory_mae_kwh':float(abs(pred-truth).mean()),
        'operating_violation_rate':float(np.mean((pred<1-1e-9)|(pred>9+1e-9))),
        'capacity_violation_rate':float(np.mean((pred< -1e-9)|(pred>10+1e-9))),
        'increment_violation_rate':float(np.mean((inc<lo-1e-9)|(inc>hi+1e-9))),
        'anchor_max_change_kwh':float(abs(anchors).max()),
        'true_operating_violation_rate':float(np.mean((truth<1-1e-9)|(truth>9+1e-9)))}


def validate_bank_box(bank,box):
    if np.min(bank.temperature)<box['temperature_min']-1e-9 or np.max(bank.temperature)>box['temperature_max']+1e-9:raise ValueError('Temperature outside box')
    for u in (bank.u0,bank.u1):
        if abs(u).max()>box['maximum_absolute_power']+1e-9:raise ValueError('Power outside box')
        if (ref.DT*np.maximum(u,0)).sum(axis=1).max()>box['cumulative_charge_max']+1e-9:raise ValueError('Charge outside box')
        if (ref.DT*np.maximum(-u,0)).sum(axis=1).max()>box['cumulative_discharge_max']+1e-9:raise ValueError('Discharge outside box')


def allocate_replications(weights,difference,sigma,total,method,cost=2.):
    """Fixed conditional on frozen predictions, no outcomes. Equal-cost exact discrete allocation."""
    weights=np.asarray(weights);difference=np.asarray(difference)
    if total<len(weights):raise ValueError('Every menu point needs at least one observation')
    if method not in ('uniform','contrast'):raise ValueError(method)
    counts=np.ones(len(weights),dtype=int)
    coefficients=weights**2*difference**2*np.asarray(sigma)**2
    for _ in range(total-len(weights)):
        idx=int(np.argmin(counts)) if method=='uniform' else int(np.argmax(coefficients/(counts*(counts+1)*cost)))
        counts[idx]+=1
    return counts


def frozen_contrast(candidate,reference,means,counts,weights,sigma,alpha,margin):
    """One prespecified look, models/design independent of these observations, known Gaussian noise."""
    d=np.asarray(candidate)-np.asarray(reference);weights=np.asarray(weights);counts=np.asarray(counts)
    estimate=float(weights@(np.asarray(candidate)**2-np.asarray(reference)**2-2*d*np.asarray(means)))
    variance=float(4*np.sum(weights**2*d**2*np.asarray(sigma)**2/counts))
    se=float(np.sqrt(max(variance,0)));critical=float(norm.ppf(1-alpha))
    upper=estimate+critical*se
    return {'estimated_mse_difference':estimate,'standard_error':se,'critical_value':critical,
            'upper_mse_difference':upper,'accepted':bool(upper < -margin)}


def moment_certificate(z,weights,means,counts,sigma,alpha):
    """Uniform over all coefficient pairs, on this fixed menu/dictionary/design only."""
    z=np.asarray(z);weights=np.asarray(weights);counts=np.asarray(counts)
    if np.any(counts<=0):raise ValueError('Unobserved menu point has no Gaussian moment certificate')
    second=z.T@(weights[:,None]*z)
    mean=z.T@(weights*np.asarray(means))
    variance=z.T@((weights**2*np.asarray(sigma)**2/counts)[:,None]*z)
    eigenvalues,eigenvectors=np.linalg.eigh(variance)
    tolerance=max(float(eigenvalues.max()),1e-30)*1e-11
    positive=eigenvalues>tolerance;rank=int(positive.sum())
    if rank==0:critical=0.;inverse=np.zeros_like(variance)
    else:
        critical=float(chi2.ppf(1-alpha,rank))
        inverse=(eigenvectors[:,positive]/eigenvalues[positive])@eigenvectors[:,positive].T
    return {'second':second,'mean':mean,'variance':variance,'inverse':inverse,'rank':rank,'critical_value':critical}


def moment_upper(candidate,reference,certificate,margin):
    candidate=np.asarray(candidate);reference=np.asarray(reference);d=candidate-reference
    s=certificate['second'];g=certificate['mean'];v=certificate['variance']
    estimate=float(candidate@s@candidate-reference@s@reference-2*d@g)
    radius=float(2*np.sqrt(max(certificate['critical_value']*(d@v@d),0)))
    return {'estimated_mse_difference':estimate,'standard_error':float(2*np.sqrt(max(d@v@d,0))),
            'critical_value':float(np.sqrt(certificate['critical_value'])),'upper_mse_difference':estimate+radius,
            'accepted':bool(estimate+radius < -margin)}


def encode_gray4(model):
    if model.kind=='gray3':return np.r_[model.coefficients,0.]
    if model.kind=='gray4':return model.coefficients.copy()
    raise ValueError('Moment dictionary must be the fixed gray4 dictionary')


def scoped_charge_feature(u,measured_regime,*,scope,provenance):
    """Unused future API. Global anchors cannot silently become regime-specific anchors."""
    if scope!='nominal_regime_only':raise ValueError('Charge-offset extension forbidden under global hard anchors')
    if provenance!='observed_before_prediction':raise ValueError('An oracle teacher flag is not an observed regime')
    z=np.asarray(measured_regime,dtype=float)
    return z[:,None]*np.cumsum(ref.DT*np.maximum(u,0),axis=1)


def cost_rows(suite,seed,mechanism,budget,method,stages):
    rows=[{'suite':suite,'seed':seed,'mechanism':mechanism,'total_budget':budget,'method':method,
           'stage':stage,'observation_id':obs,'physical_rollouts':2}
          for stage,ids in stages.items() for obs in ids]
    ids=[row['observation_id'] for row in rows]
    if len(rows)!=budget or len(ids)!=len(set(ids)):raise AssertionError('Incorrect or duplicate observation cost')
    return rows
