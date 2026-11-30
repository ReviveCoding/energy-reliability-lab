"""Causal model/action ablations and delayed empirical tail calibration.

The 2x2 comparison holds information fixed: latent Gaussian versus AR(1),
and shared expert hull versus direct quantiles. Tail calibration is a third,
separately reported intervention. There is no new coverage or regret theorem.
"""
from collections import deque
import json
from dataclasses import asdict
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import ndtr, ndtri, softmax
from bridge import future9, reference, v2, v3, v4, v5

Params = future9.Params

def calibration_state(cal, p, likelihood=False):
    m, v, loss = p.mean, p.innovation/max(1e-8, 1-p.rho*p.rho), 0.
    for y in cal:
        if np.isfinite(y):
            s = max(1e-12, v+p.outcome_noise)
            loss += .5*(np.log(s)+(y-m)**2/s)
            gain = v/s
            m += gain*(y-m); v *= 1-gain
        m = p.mean+p.rho*(m-p.mean)
        v = p.rho*p.rho*v+p.innovation
    return float(loss) if likelihood else (float(m), float(v))

def fit_ar1(cal):
    cal = np.asarray(cal, float)
    mean = float(np.nanmean(cal)); variance = max(1e-4, float(np.nanvar(cal)))
    finite = np.isfinite(cal[1:]) & np.isfinite(cal[:-1])
    x, y = cal[:-1][finite]-mean, cal[1:][finite]-mean
    rho = float(np.clip(x@y/max(x@x, 1e-12), 0., .995))
    q = max(variance*1e-4, float(np.mean((y-rho*x)**2)))
    p = Params(mean, rho, q, 0.)
    return p, dict(model='ar1', fit_success=True, fit_status=0,
        fit_iterations=0, calibration_n=int(np.isfinite(cal).sum()),
        adjacent_pairs=int(finite.sum()), **asdict(p))

def fit_latent(cal, maxiter=500):
    """The v9 likelihood, with missing updates and deterministic multistarts."""
    cal = np.asarray(cal, float)
    ar, _ = fit_ar1(cal)
    mean, variance = ar.mean, max(1e-4, float(np.nanvar(cal)))
    lo, hi = np.log(variance*1e-4), np.log(variance*2)
    starts = [[ar.rho, np.log(max(variance*1e-4, ar.innovation)), lo],
              [min(.95,max(.05,ar.rho)), np.log(.5*variance*max(.01,1-ar.rho**2)), np.log(.5*variance)]]
    def fun(x):
        p = Params(mean,float(x[0]),float(np.exp(x[1])),float(np.exp(x[2])))
        return calibration_state(cal,p,True)
    bounds=[(0.,.995),(lo,hi),(lo,hi)]
    records=[]
    for start in starts:
        start=np.clip(start,[0.,lo,lo],[.995,hi,hi])
        r=minimize(fun,start,method='L-BFGS-B',bounds=bounds,
                   options={'maxiter':maxiter,'ftol':1e-10,'maxls':40})
        records.append((r, float(fun(start))))
    usable=[r for r,_ in records if np.isfinite(r.fun)]
    if not usable: raise RuntimeError('all latent likelihood fits are nonfinite')
    best=min(usable,key=lambda r:r.fun); x=best.x
    p=Params(mean,float(x[0]),float(np.exp(x[1])),float(np.exp(x[2])))
    return p,dict(model='latent',fit_success=bool(best.success),fit_status=int(best.status),
        fit_iterations=int(best.nit),fit_objective=float(best.fun),
        initial_objective=min(s for _,s in records),
        failed_starts=int(sum(not r.success for r,_ in records)),
        fit_attempts=json.dumps([dict(success=bool(r.success),status=int(r.status),iterations=int(r.nit),
            objective=float(r.fun),initial_objective=initial) for r,initial in records],sort_keys=True),
        calibration_n=int(np.isfinite(cal).sum()),
        outcome_floor=float(variance*1e-4),outcome_at_floor=bool(p.outcome_noise<=variance*1.00001e-4),**asdict(p))

class Filter(future9.DelayedFilter):
    def __init__(self, cal, params, lag=24):
        self.p,self.lag=params,lag
        m,v=calibration_state(cal,params)
        # Historical calibration slots never receive another release in this
        # conditional-initialization contract. Only current-state uncertainty
        # must be retained; subsequently issued Y slots are created by advance.
        self.mean=np.zeros(lag+1);self.mean[0]=m
        self.cov=np.zeros((lag+1,lag+1));self.cov[0,0]=v
        self.clock=0;self.observations=0

def distributions(cal,cr,y,releases,cfg,params=None):
    if params is None:
        p1,l1=fit_latent(cal,cfg['latent_maxiter']);p2,l2=fit_ar1(cal)
        params={'latent':p1,'ar1':p2};logs=[l1,l2]
    else:logs=[]
    filters={name:Filter(cal,p,cfg['release_lags'][-1]) for name,p in params.items()}
    err=cr-np.asarray(cal)[:,None]
    bias=np.nanmean(err,axis=0);noise=np.maximum(1e-6,np.nanvar(err,axis=0))
    history=[];pred={name:np.empty((len(y),2)) for name in filters}
    timing=[]
    for t in range(len(y)):
        for stage,lag in enumerate(cfg['release_lags']):
            i=t-lag
            if i<0:continue
            if stage==2:
                if not np.isfinite(y[i]):continue
                for f in filters.values():f.observe(i,float(y[i]),0.,lag)
                if np.isfinite(releases[i]).all():history.append(releases[i]-y[i])
            else:
                if not np.isfinite(releases[i,stage]):continue
                b=float(bias[stage])
                if history:
                    recent=np.asarray(history[-cfg['bias_window']:]);prior=cfg['bias_prior_mass']
                    b=float((prior*bias[stage]+recent[:,stage].sum())/(prior+len(recent)))
                for f in filters.values():f.observe(i,float(releases[i,stage]-b),float(noise[stage]),lag)
            timing.append((t,i,stage,lag))
        for name,f in filters.items():pred[name][t]=f.forecast();f.advance()
    for log in logs:
        log.update(release_bias_1=float(bias[0]),release_bias_2=float(bias[1]),
                   release_variance_1=float(noise[0]),release_variance_2=float(noise[1]))
    return pred,logs,timing

def historical_errors(cal,cr,cfg):
    """Prequential tail errors on the latter historical half, held from fitting.

    This entire historical data set is matured before scored clock zero.
    First 24 validation origins initialize pending releases; none are scored.
    """
    split=len(cal)//2
    pred,logs,_=distributions(cal[:split],cr[:split],cal[split:],cr[split:],cfg)
    result={}
    for name,dist in pred.items():
        z=(cal[split:]-dist[:,0])/dist[:,1]
        z=z[cfg['warmup_origins']:]
        result[name]=z[np.isfinite(z)][-cfg['calibration_window']:]
        if len(result[name])<cfg['calibration_minimum']:
            raise ValueError('insufficient matured historical calibration errors')
    return result,logs

def reduced_legacy(cal,cr,y,releases,cfg,scale=1.,centers=None):
    """Exact v8 Gaussian/expert subset; irrelevant tail learners omitted.

    Equality to the frozen full v8 implementation is tested on complete data.
    Missing targets/releases are skipped without compressing time.
    """
    finite=np.isfinite(cal)&np.isfinite(cr).all(1)
    c=np.asarray(cal)[finite];r=cr[finite]
    experts=cfg['experts'];k=len(experts);n=len(y);alpha=cfg['alpha']
    policies={name:v3.Policy(name,c,cfg) for name in experts}
    model=v4.FiltrationModel(c,r,cfg['risk_window'])
    expert_model=reference.original.MaturedRiskModel(c,r,cfg['risk_window'])
    ledger=reference.SignedLedger(k);frozen=[];matured=0
    bounds={name:np.empty((n,2)) for name in experts+['gradient_gaussian']}
    weights=np.empty((n,k))
    initial=policies[experts[0]]
    score_scale=max(1e-8,float(v2.interval_score(c,-initial.left,initial.right,alpha).mean()))
    def support_at(i):return -float(centers[i])/scale if centers is not None else None
    def hint(i,stage):
        mu,sd=model.prior if stage==0 else model.predict('joint',stage,releases[i])
        return v5.expected_mixture_gradient(frozen[i],mu,sd,support_at(i))[0]
    for t in range(n):
        for stage,lag in enumerate(cfg['release_lags'],1):
            i=t-lag
            if i<0:continue
            if stage<3:
                if not np.isfinite(releases[i,:stage]).all():continue
                coef,sigma=expert_model.params[stage-1]
                mu=float(coef[0]+coef[1]*releases[i,stage-1])
                for p in policies.values():p.early(i,stage,mu,sigma)
                ledger.replace(i,(i,stage),stage+1,hint(i,stage))
            else:
                if not np.isfinite(y[i]):continue
                for p in policies.values():p.final(i,float(y[i]))
                ledger.replace(i,(i,'final'),4,v5.mixture_gradient(frozen[i],float(y[i])))
                if np.isfinite(releases[i]).all():
                    model.append(float(y[i]),releases[i],i+lag,t)
                    expert_model.append_matured(float(y[i]),releases[i])
                matured+=1
        if t and t%cfg['risk_refit_period']==0:model.fit();expert_model.fit()
        for name,p in policies.items():bounds[name][t]=p.issue(t,support_at(t))
        bank=np.array([bounds[name][t] for name in experts])
        rate=cfg['mixture_eta']/np.sqrt(1+matured)
        w=softmax(-rate*(ledger.total-ledger.total.mean())/score_scale)
        issued=reference.IssuedMixture.freeze(t,bank,w,alpha)
        frozen.append(issued);weights[t]=w;bounds['gradient_gaussian'][t]=[issued.lower,issued.upper]
        ledger.issue(t);ledger.replace(t,(t,'prior'),1,hint(t,0))
    bank=np.stack([bounds[e] for e in experts],axis=1)
    diagnostics={'ledger_error':ledger.error(),
        'policy_ledger_error':max(p.ledger.accounting_error() for p in policies.values()),
        'minimum_weight':float(weights.min()),'weight_sum_error':float(np.max(abs(weights.sum(1)-1)))}
    return bank,bounds,diagnostics

def dormplus_missing(bank,y,alpha,delay):
    n,k,_=bank.shape;bounds=np.empty((n,2));weights=np.empty((n,k));state=np.zeros(k)
    for t in range(n):
        i=t-delay
        if i>=0 and np.isfinite(y[i]):
            lo,hi=bounds[i];derivative=np.array([-1+2/alpha*(y[i]<lo),1-2/alpha*(y[i]>hi)])
            gradient=bank[i]@derivative
            arrived=float(gradient@weights[i])-gradient
            state=np.maximum(0.,state+arrived)
        total=float(state.sum());w=state/total if total>0 else np.full(k,1/k)
        weights[t]=w;bounds[t]=w@bank[t]
    return bounds,weights

def direct_quantiles(mu,sd,alpha,support=None):
    p0=0. if support is None else float(ndtr((support-mu)/sd))
    q=mu+sd*ndtri(np.clip(p0+(1-p0)*np.array([alpha/2,1-alpha/2]),1e-14,1-1e-14))
    if support is not None:q=np.maximum(q,support)
    return q

def supported_argument(b,support):
    b=np.asarray(b,float)
    if support is None:return b
    tol=64*np.finfo(float).eps*(1+abs(support)+np.max(abs(b)))
    if np.min(b)<support-tol:raise ValueError('material interval support violation')
    return np.maximum(b,support)

def safe_expected_score(mu,sd,b,alpha,support=None):
    return future9.expected_score(mu,sd,supported_argument(b,support),alpha,support)

def safe_gradient(mu,sd,b,alpha,support=None):
    return future9.score_gradient(mu,sd,supported_argument(b,support),alpha,support)

def hull_optimum(points,mu,sd,alpha,support=None):
    """The frozen v9 convex hull algorithm with boundary-CDF roundoff guards."""
    vertices=future9.hull(points)
    if len(vertices)==1:return vertices[0].copy(),0.
    quant=direct_quantiles(mu,sd,alpha,support)
    if len(vertices)>2:
        edges=np.roll(vertices,-1,axis=0)-vertices;dif=quant-vertices
        cross=edges[:,0]*dif[:,1]-edges[:,1]*dif[:,0]
        if np.all(cross>=-1e-12):return quant,0.
    candidates=[]
    for j in range(len(vertices) if len(vertices)>2 else 1):
        a,b=vertices[j],vertices[(j+1)%len(vertices)];d=b-a
        def derivative(s):return float(safe_gradient(mu,sd,a+s*d,alpha,support)@d)
        g0,g1=derivative(0.),derivative(1.)
        step=0. if g0>=0 else 1. if g1<=0 else float(brentq(derivative,0.,1.,xtol=1e-12))
        c=a+step*d;candidates.append((safe_expected_score(mu,sd,c,alpha,support),c))
    _,best=min(candidates,key=lambda z:z[0])
    violation=max(0.,-float(np.min((np.asarray(points)-best)@safe_gradient(mu,sd,best,alpha,support))))
    return best.copy(),violation

def decisions(bank,reference_bounds,pred,history,y,cfg,scale=1.,centers=None):
    result={};diags=[];alpha=cfg['alpha'];delay=cfg['release_lags'][-1]
    for name,dist in pred.items():
        hull=np.empty((len(y),2));direct=np.empty_like(hull);empirical=np.empty_like(hull)
        zhist=deque(map(float,history[name]),maxlen=cfg['calibration_window'])
        for t,(mu,sd) in enumerate(dist):
            i=t-delay
            # Gap predictions are retrospective initialization, not issued
            # forecasts. Only evaluated, actually issued predictions may
            # contribute online calibration residuals after final maturity.
            if i>=cfg['warmup_origins'] and np.isfinite(y[i]):
                zhist.append(float((y[i]-dist[i,0])/dist[i,1]))
            support=-float(centers[t])/scale if centers is not None else None
            hull[t],kkt=hull_optimum(bank[t],mu,sd,alpha,support)
            direct[t]=direct_quantiles(mu,sd,alpha,support)
            empirical[t]=mu+sd*np.quantile(zhist,[alpha/2,1-alpha/2])
            if support is not None:empirical[t]=np.maximum(empirical[t],support)
            before=safe_expected_score(mu,sd,reference_bounds[t],alpha,support)
            after=safe_expected_score(mu,sd,hull[t],alpha,support)
            diags.append(dict(clock=t,model=name,kkt_violation=kkt,expected_score_change=after-before,
                calibration_latest_matured_issue=i if i>=cfg['warmup_origins'] else -1,calibration_rows=len(zhist)))
        result[name+'_hull']=hull;result[name+'_direct']=direct;result[name+'_empirical']=empirical
    return result,diags

def apply_calibration(bounds,reference_bounds,strength,step):
    result={}
    for model in ['latent','ar1']:
        calibrated=bounds[model+'_direct']+strength*(bounds[model+'_empirical']-bounds[model+'_direct'])
        result[model+'_calibrated']=calibrated
        result[model+'_guarded']=reference_bounds+step*(calibrated-reference_bounds)
    return result

def metrics(y,bounds,alpha,scale=1.,centers=None):
    valid=np.isfinite(y);yf=y[valid];b=bounds[valid]
    out=v3._metrics(yf,b,alpha,scale,centers[valid] if centers is not None else None)
    out['n_calendar_origins']=len(y);out['n_missing_targets']=int((~valid).sum())
    # Rolling coverage is evaluated only on complete 120-calendar-hour windows.
    covered=(y>=bounds[:,0])&(y<=bounds[:,1])
    if len(y)>=120:
        count=np.convolve(valid.astype(int),np.ones(120,dtype=int),'valid')
        roll=np.convolve((covered&valid).astype(float),np.ones(120)/120,'valid')[count==120]
        out['rolling_120_coverage_min']=float(np.min(roll)) if len(roll) else np.nan
        out['rolling_120_coverage_max']=float(np.max(roll)) if len(roll) else np.nan
    return out
