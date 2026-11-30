"""Candidate-specific independent audits and finite-schedule bounded betting.

Only v9/signal is writable. All candidate constructors are inherited read-only
from the frozen v8 implementation. No truth or evaluation labels enter decide.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key]='1'
import sys, json, hashlib, math
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
LAB=ROOT.parents[1]
sys.path.insert(0,str(LAB/'v8/market_signal'))
from common import load_module, normalize
old8=load_module('signal_v8_frozen_dependency_v9',LAB/'v8/market_signal/sentinel.py')
import numpy as np
from scipy.special import logsumexp

ARMS=('split_eb','independent_eb','split_betting','independent_betting')
INDEPENDENT_CURRENT=frozenset(('spectral','p0_only'))
BETTING_C=np.array([.99,.9,.75,.5,.25,.125,.0625,.03125,.015625,.0078125,
                    .00390625,.001953125,.0009765625,.00048828125,.000244140625,.0001220703125])

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def encode(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,Path):return str(value)
    raise TypeError(type(value).__name__)

def dump(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=encode,allow_nan=False)+'\n')

def fast_unsupervised(law_counts,p0,event_counts,cfg):
    """Identical two base forecasts; unused legacy robust-gate LPs omitted."""
    E,B=law_counts.shape
    Ahat=(law_counts+1)/(law_counts.sum(0)[None]+E)
    p1,_=old8.old6.v5.old4.shrink_prior(p0,Ahat,event_counts,cfg,True)
    return Ahat,{'mature_baseline':Ahat*p0[None],'spectral':Ahat*p1[None]},{}

def log_betting_capital(m,x,counts,c=BETTING_C):
    """Uniform mixture of fixed, nonnegative test martingales.

    For each c in (0,1), lambda(m)=-c/(1-m) is fixed before audit.
    Product_t[1+lambda(m)(X_t-m)] has mean one under E[X_t|past]=m,
    and is a supermartingale for the composite null E[X_t|past]>=m.
    Its factors and capital are increasing in m, giving a monotone upper CI.
    """
    if not 0<=m<1:raise ValueError('m must be in [0,1)')
    factors=1+c[:,None]*(m-x[None,:])/(1-m)
    if np.any(factors<=0):raise AssertionError('Betting factor not positive')
    return float(logsumexp(np.log(factors)@counts)-math.log(len(c)))

def betting_upper(values,lower,upper,delta):
    """Fixed-time CI at one planned look, with a pre-audit finite support."""
    values=np.asarray(values,float)
    if not len(values):return float(upper)
    if not 0<delta<1 or lower>upper:raise ValueError('Invalid bound inputs')
    if np.any(values<lower-1e-12) or np.any(values>upper+1e-12):
        raise AssertionError('Loss outside frozen full support')
    span=upper-lower
    if span<=1e-15:return float(upper)
    unique,counts=np.unique(values,return_counts=True)
    x=(unique-lower)/span
    if np.any(x < -1e-12) or np.any(x > 1+1e-12):raise AssertionError('Scaling failure')
    # Only roundoff at the exact support endpoints is corrected here.
    x=np.minimum(1.,np.maximum(0.,x))
    cutoff=math.log(1/delta)
    lo=0.;hi=1-1e-12
    if log_betting_capital(hi,x,counts)<cutoff:return float(upper)
    for _ in range(48):
        mid=(lo+hi)/2
        if log_betting_capital(mid,x,counts)>=cutoff:hi=mid
        else:lo=mid
    # Retain the upper bracket and outward-round. No Monte Carlo inversion.
    return min(float(upper),float(np.nextafter(lower+span*hi,np.inf)))

def prepare(law_counts,p0,event_counts,current,cfg,unsup=None):
    fit=current[::2]
    if unsup is None:unsup=fast_unsupervised(law_counts,p0,event_counts,cfg)
    Q0,r,Ahat,raw,pool6,pool8,logs=old8.prepare_candidates(law_counts,p0,event_counts,fit,cfg,unsup)
    return Q0,r,pool8,raw

def decide(law_counts,p0,event_counts,current,cfg,unsup=None):
    """Current prefix only. No scenario, truth, future labels or evaluation set."""
    current=np.asarray(current,int)
    Q0,r,pool,raw=prepare(law_counts,p0,event_counts,current,cfg,unsup)
    odd=current[1::2]
    delta=cfg['risk_delta']/(len(pool)*len(cfg['current_label_budgets']))
    bounds_by_arm={a:[] for a in ARMS}
    outputs={'mature_baseline':Q0.copy(),'p0_only':pool['p0_only']['joint'].copy(),
             'spectral':pool['spectral']['joint'].copy(),
             'supervised_fit':pool['supervised_fit']['joint'].copy()}
    outputs['supervised_all']=old8.with_contract(old8.old6.smoothed_joint(current,*Q0.shape,cfg['smoothing']),r) if len(current) else Q0.copy()
    for name,item in pool.items():
        difference=item['difference'];lo=float(difference.min());hi=float(difference.max())
        rank_values=difference[odd[:,0],odd[:,1]] if len(odd) else np.empty(0)
        rank=float(rank_values.mean()) if len(odd) else 0.
        scopes={'odd':odd}
        if name in INDEPENDENT_CURRENT:scopes['all']=current
        computed={}
        for scope,audit in scopes.items():
            if len(audit)<2:
                computed[(scope,'eb')]=None;computed[(scope,'betting')]=None;continue
            values=difference[audit[:,0],audit[:,1]]
            computed[(scope,'eb')]=old8.empirical_bernstein_upper(values,hi-lo,delta)
            computed[(scope,'betting')]=betting_upper(values,lo,hi,delta)
        for arm in ARMS:
            allocation,method=arm.split('_')
            scope='all' if allocation=='independent' and name in INDEPENDENT_CURRENT else 'odd'
            audit=scopes[scope]
            upper=computed[(scope,method)]
            bounds_by_arm[arm].append(dict(candidate=name,upper=upper,ranking_empirical_difference=rank,
                audit_empirical_difference=float(difference[audit[:,0],audit[:,1]].mean()) if len(audit) else None,
                support_lower=lo,support_upper=hi,full_range=hi-lo,audit_scope=scope,
                audit_labels=len(audit),fit_labels=(len(current)+1)//2 if name not in INDEPENDENT_CURRENT else 0,
                per_candidate_delta=delta,planned_checks=len(cfg['current_label_budgets']),
                candidate_forecast_sha256=old8.forecast_hash(item['joint'])))
    decisions={}
    for arm in ARMS:
        bounds=bounds_by_arm[arm]
        eligible=[b for b in bounds if b['upper'] is not None and b['upper'] < -cfg['minimum_gain']]
        if eligible:
            selected=min(eligible,key=lambda b:(b['ranking_empirical_difference'],b['candidate']))
            name=selected['candidate'];upper=selected['upper']
            outputs[arm]=pool[name]['joint'].copy()
        else:name='baseline';upper=0.;outputs[arm]=Q0.copy()
        decisions[arm]=dict(selected=name,upper=upper,adopted=name!='baseline',
            eligible_candidates=sorted(b['candidate'] for b in eligible),bounds=bounds)
    for Q in outputs.values():
        if not np.allclose(Q.sum(1),r,rtol=0,atol=3e-15):raise AssertionError('Event contract changed')
    return outputs,decisions,pool

def expected_loss(Q,truth):
    return -float(np.sum(truth*np.log(normalize(Q))))

def acquire(get_prefix,decider,budgets,cap,arm,delay=0,horizon=1024):
    """Retrospective batch-label service with known deterministic response delay.

    Cohort is iid from a fixed current episode. Only requested, returned prefixes
    enter the learner. Baseline predicts while batches are in flight. A batch
    whose known delivery time cannot precede the horizon is not requested.
    No forecast is backdated and unused future cached decisions are inaccessible.
    """
    now=0;last=None;trace=[];requested=0
    for n in budgets:
        if n<=0 or n>cap:continue
        if now+delay>=horizon:break
        requested=n;now+=delay
        current=get_prefix(n)
        outputs,decisions,_=decider(current)
        decision=decisions[arm]
        last=(outputs[arm].copy(),decision)
        trace.append(dict(requested_labels=n,received_labels=len(current),returned_time=now,
                          adopted=decision['adopted'],selected_candidate=decision['selected']))
        if decision['adopted']:break
    return last,requested,now,trace
