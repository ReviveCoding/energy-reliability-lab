"""Nested finite-anchor battery repairs and independent low-rank risk contrasts.

The certificate is conditional on a fixed finite menu and independent known
Gaussian pair noise. It is not a distribution-free or target-shift guarantee.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import sys
import itertools
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import chi2, norm

V4=Path(__file__).resolve().parents[2]/'v4'/'physical'
if str(V4) not in sys.path: sys.path.append(str(V4))
import reference_v1 as ref
import legacy_v3 as legacy

COLUMNS={'gray4':(0,1,2,3), 'gray5_cd':(0,1,2,3,6),
         'gray6_soc':(0,1,2,3,4,5), 'gray7':tuple(range(7))}

@dataclass
class Model:
    kind: str
    coefficients: np.ndarray
    constrained: bool=False
    min_slack: float | None=None


def basis(s0, temperature, u):
    c=np.cumsum(ref.DT*np.maximum(u,0),axis=1)
    d=np.cumsum(ref.DT*np.maximum(-u,0),axis=1)
    tc=((np.asarray(temperature)-20)/10)[:,None]
    s=(np.asarray(s0)-.5)[:,None]
    return np.stack([d,c*tc,d*tc,legacy.area(u),c*s,d*s,c*d/10],axis=-1)


def response(bank):
    return basis(bank.s0,bank.temperature,bank.u1)[:,-1]-basis(bank.s0,bank.temperature,bank.u0)[:,-1]


def vertex_constraints(box):
    """All vertices of affine incremental efficiency expressions on the declared box."""
    rows=[];lo=[];hi=[]
    for temp,s,exposure in itertools.product(
        ((box['temperature_min']-20)/10,(box['temperature_max']-20)/10),
        (box['soc_min']-.5,box['soc_max']-.5),
        (0.,box['cumulative_discharge_max'])):
        rows.append([0,temp,0,-exposure/10,s,0,exposure/10])
        lo.append(.8-.93);hi.append(.98-.93)
    for temp,s,exposure in itertools.product(
        ((box['temperature_min']-20)/10,(box['temperature_max']-20)/10),
        (box['soc_min']-.5,box['soc_max']-.5),
        (0.,box['cumulative_charge_max'])):
        rows.append([-1,0,-temp,-exposure/10,0,-s,-exposure/10])
        lo.append(1/.98-1/.94);hi.append(1/.8-1/.94)
    return np.asarray(rows,dtype=float),np.asarray(lo),np.asarray(hi)


def fit_gray(z,y,sigma,kind,box,constrained=True,area_penalty=4.,cd_penalty=4.):
    ix=np.array(COLUMNS[kind]);x=np.asarray(z)[:,ix]
    penalty=np.array([1.,1.,1.,area_penalty,1.,1.,cd_penalty])[ix]
    h=x.T@x+sigma**2*np.diag(penalty);g=x.T@np.asarray(y)
    unconstrained=np.linalg.solve(h,g)
    if constrained:
        a,low,high=vertex_constraints(box);a=a[:,ix]
        if np.min(np.minimum(a@unconstrained-low,high-a@unconstrained))>=-1e-12:
            beta=unconstrained
        else:
            objective_scale=max(float(np.linalg.norm(h,ord=2)),float(np.linalg.norm(g)),1.)
            result=minimize(lambda b:(.5*b@h@b-g@b)/objective_scale,np.zeros(len(ix)),jac=lambda b:(h@b-g)/objective_scale,
                constraints=[LinearConstraint(a,low,high)],method='SLSQP',
                options={'ftol':1e-12,'maxiter':400})
            beta=result.x
            slack=float(np.min(np.minimum(a@beta-low,high-a@beta)))
            if not result.success or slack < -1e-8:
                raise RuntimeError(f'Constrained fit failed: {result.message}; slack={slack}')
        slack=float(np.min(np.minimum(a@beta-low,high-a@beta)))
    else: beta=unconstrained;slack=None
    full=np.zeros(7);full[ix]=beta
    return Model(kind,full,constrained,slack)


def fit_old(x,y,sigma):
    return Model('old',legacy.fit_old(x,y,sigma).old_weights)


def fit_area(x,a,y,sigma,gamma,area_penalty=4.):
    m=legacy.fit_area(x,a,y,sigma,gamma,area_penalty)
    return Model('old_area',np.r_[m.old_weights,m.area_weight])


def correction(model,s0,temp,u,ns):
    if model.kind.startswith('gray') or model.kind=='mixture_gray':
        return basis(s0,temp,u)@model.coefficients
    old=legacy.old_basis(s0,temp,u,ns)
    if model.kind=='old': return old@model.coefficients
    if model.kind=='old_area': return old@model.coefficients[:-1]+legacy.area(u)*model.coefficients[-1]
    raise ValueError(model.kind)


def predict(model,bank,ns):
    return correction(model,bank.s0,bank.temperature,bank.u1,ns)[:,-1]-correction(model,bank.s0,bank.temperature,bank.u0,ns)[:,-1]


def mix_models(reference,candidates,weights,box):
    weights=np.asarray(weights,dtype=float)
    if (weights < -1e-12).any() or weights.sum()>1+1e-12: raise ValueError('Convex repair weights required')
    beta=reference.coefficients.copy()
    for w,m in zip(weights,candidates): beta+=w*(m.coefficients-reference.coefficients)
    a,lo,hi=vertex_constraints(box)
    slack=float(np.min(np.minimum(a@beta-lo,hi-a@beta)))
    return Model('mixture_gray',beta,reference.constrained and all(m.constrained for m in candidates),slack)


def validate_box(bank,box):
    if bank.s0.min()<box['soc_min']-1e-12 or bank.s0.max()>box['soc_max']+1e-12: raise ValueError('Initial SOC outside box')
    if bank.temperature.min()<box['temperature_min']-1e-12 or bank.temperature.max()>box['temperature_max']+1e-12: raise ValueError('Temperature outside box')
    for u in (bank.u0,bank.u1):
        if abs(u).max()>box['power_max']+1e-12: raise ValueError('Power outside box')
        if (ref.DT*np.maximum(u,0)).sum(axis=1).max()>box['cumulative_charge_max']+1e-12:raise ValueError('Charge outside box')
        if (ref.DT*np.maximum(-u,0)).sum(axis=1).max()>box['cumulative_discharge_max']+1e-12:raise ValueError('Discharge outside box')


def evaluate(model,bank,strength,degraded,ns):
    truths=[];preds=[];increments=[]
    for u in (bank.u0,bank.u1):
        truths.append(legacy.teacher(bank.s0,bank.temperature,u,strength,degraded))
        p=ref.baseline(bank.s0,u)+correction(model,bank.s0,bank.temperature,u,ns)
        preds.append(p);increments.append(np.diff(np.c_[ref.CAPACITY*bank.s0,p],axis=1))
    err=preds[1][:,-1]-preds[0][:,-1]-truths[1][:,-1]+truths[0][:,-1]
    p=np.concatenate(preds);truth=np.concatenate(truths);inc=np.concatenate(increments);u=np.concatenate([bank.u0,bank.u1])
    lo=ref.DT*(.8*np.maximum(u,0)-np.maximum(-u,0)/.8)
    hi=ref.DT*(.98*np.maximum(u,0)-np.maximum(-u,0)/.98)
    sa,ta,ua,_,_=ref.anchor_system()
    ach=correction(model,sa,ta,ua,ns)
    return {'response_mae_kwh':float(abs(err).mean()),'response_mse_kwh2':float(np.mean(err**2)),
      'trajectory_mae_kwh':float(abs(p-truth).mean()),'anchor_max_change_kwh':float(abs(ach).max()),
      'operating_violation_rate':float(np.mean((p<1-1e-9)|(p>9+1e-9))),
      'capacity_violation_rate':float(np.mean((p< -1e-9)|(p>10+1e-9))),
      'increment_violation_rate':float(np.mean((inc<lo-1e-9)|(inc>hi+1e-9))),
      'true_operating_violation_rate':float(np.mean((truth<1-1e-9)|(truth>9+1e-9)))}


def allocate(weights,directions,sigma,total,method):
    weights=np.asarray(weights);d=np.asarray(directions)
    if d.ndim==1:d=d[:,None]
    if total<len(weights):raise ValueError('At least one observation per menu point required')
    counts=np.ones(len(weights),dtype=int)
    if method=='uniform':coeff=np.ones(len(weights))
    elif method=='contrast':
        if d.shape[1]!=1:raise ValueError('One frozen contrast expected')
        coeff=weights**2*d[:,0]**2*sigma**2
    elif method=='trace':
        normsq=np.sum(weights[:,None]*d**2,axis=0)
        scale=np.sqrt(np.maximum(normsq,1e-30))
        coeff=weights**2*np.sum((d/scale)**2,axis=1)*sigma**2
    else:raise ValueError(method)
    for _ in range(total-len(weights)):
        pick=int(np.argmin(counts)) if method=='uniform' else int(np.argmax(coeff/(counts*(counts+1))))
        counts[pick]+=1
    return counts


def scalar_bound(candidate,reference,means,counts,weights,sigma,alpha,margin):
    d=np.asarray(candidate)-np.asarray(reference)
    estimate=float(weights@(np.asarray(candidate)**2-np.asarray(reference)**2-2*d*means))
    variance=float(4*np.sum(weights**2*d**2*sigma**2/counts))
    se=np.sqrt(max(variance,0));radius=float(norm.ppf(1-alpha)*se)
    return {'estimate':estimate,'upper':estimate+radius,'radius':radius,'standard_error':float(se),
            'rank':1 if variance>0 else 0,'critical':float(norm.ppf(1-alpha)),
            'accepted':bool(estimate+radius < -margin)}


def direction_moments(directions,reference,means,counts,weights,sigma,alpha):
    d=np.asarray(directions)
    if d.ndim==1:d=d[:,None]
    second=d.T@(weights[:,None]*d)
    g=d.T@(weights*(means-reference))
    covariance=d.T@((weights**2*sigma**2/counts)[:,None]*d)
    eig,vec=np.linalg.eigh(covariance)
    positive=eig>max(float(eig.max()),1e-30)*1e-11
    rank=int(positive.sum());critical=float(chi2.ppf(1-alpha,rank)) if rank else 0.
    inverse=(vec[:,positive]/eig[positive])@vec[:,positive].T if rank else np.zeros_like(covariance)
    return {'second':second,'mean':g,'covariance':covariance,'inverse':inverse,'rank':rank,'chi2':critical}


def direction_bound(lam,moment):
    lam=np.asarray(lam,dtype=float)
    estimate=float(lam@moment['second']@lam-2*lam@moment['mean'])
    se=float(2*np.sqrt(max(lam@moment['covariance']@lam,0)))
    radius=float(np.sqrt(moment['chi2'])*se)
    return {'estimate':estimate,'upper':estimate+radius,'radius':radius,'standard_error':se,
            'rank':moment['rank'],'critical':float(np.sqrt(moment['chi2']))}


def choose_direction(moment,margin,grid_denominator=20):
    dimension=len(moment['mean'])
    if dimension==1:
        denom=float(moment['second'][0,0]);adjusted=float(moment['mean'][0]-np.sqrt(max(moment['chi2']*moment['covariance'][0,0],0)))
        lam=np.array([np.clip(adjusted/denom,0,1) if denom>1e-30 else 0.])
    elif dimension==2:
        candidates=[np.array([i,j],dtype=float)/grid_denominator for i in range(grid_denominator+1) for j in range(grid_denominator+1-i)]
        lam=min(candidates,key=lambda a:direction_bound(a,moment)['upper'])
    else:raise ValueError('This prespecified pilot supports rank one or two direction spaces')
    decision=direction_bound(lam,moment);decision['accepted']=bool(decision['upper'] < -margin)
    decision['weights']=lam
    decision['deployed_weights']=lam if decision['accepted'] else np.zeros(dimension)
    return decision


def cost_rows(seed,mechanism,budget,method,stages,suite):
    rows=[{'suite':suite,'seed':seed,'mechanism':mechanism,'total_budget':budget,'method':method,
           'stage':stage,'observation_id':obs,'physical_rollouts':2} for stage,ids in stages.items() for obs in ids]
    ids=[r['observation_id'] for r in rows]
    if len(rows)!=budget or len(ids)!=len(set(ids)):raise AssertionError('Budget duplicated or missing')
    return rows
