"""Causal delayed-observation state filtering and expected-score decisions.

No target beyond its final maturity enters a deployable method. Oracle filters
know DGP parameters, never realized future states or outcomes. All methods use
the same v8 expert bank. State filtering and convex score minimization are
standard techniques, not a new Kalman or regret theorem.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import ndtr, ndtri
from bridge import v3


@dataclass(frozen=True)
class Params:
    mean: float
    rho: float
    innovation: float
    outcome_noise: float


def scalar_calibration(cal, p, likelihood=False):
    m, v, loss = p.mean, p.innovation/max(1e-8, 1-p.rho*p.rho), 0.
    for y in cal:
        s = v+p.outcome_noise
        loss += .5*(np.log(s)+(y-m)**2/s)
        gain = v/s
        m += gain*(y-m)
        v *= 1-gain
        m = p.mean+p.rho*(m-p.mean)
        v = p.rho*p.rho*v+p.innovation
    return float(loss) if likelihood else (float(m), float(v))


def fit_params(cal):
    """Gaussian state-space MLE on historical calibration outcomes only."""
    cal = np.asarray(cal, float)
    mean, variance = float(cal.mean()), max(1e-4, float(cal.var()))
    ac1 = float(np.mean((cal[1:]-mean)*(cal[:-1]-mean)))
    ac2 = float(np.mean((cal[2:]-mean)*(cal[:-2]-mean)))
    rho = float(np.clip(ac2/max(ac1, 1e-8), .05, .95)) if ac1 > .02*variance else .05
    statevar = float(np.clip(ac1/rho, .1*variance, .9*variance))
    x0 = [rho, np.log(statevar*(1-rho*rho)), np.log(max(.1*variance, variance-statevar))]
    def fun(x):
        return scalar_calibration(cal, Params(mean,float(x[0]),float(np.exp(x[1])),float(np.exp(x[2]))), True)
    bounds = [(0., .995), (np.log(variance*1e-4), np.log(variance*2)),
              (np.log(variance*1e-4), np.log(variance*2))]
    result = minimize(fun,x0,method='L-BFGS-B',bounds=bounds,options={'maxiter':100,'ftol':1e-10})
    x = result.x if np.isfinite(result.fun) and result.fun <= fun(x0)+1e-8 else np.asarray(x0)
    return Params(mean,float(x[0]),float(np.exp(x[1])),float(np.exp(x[2]))), {
        'fit_success':bool(result.success),'fit_status':int(result.status),'fit_iterations':int(result.nit),
        'fit_objective':float(fun(x)),'initial_objective':float(fun(x0)), 'calibration_n':len(cal)}


class DelayedFilter:
    """State [current latent z_t, Y_(t-1), ..., Y_(t-L)].

    Retaining latent historical outcomes accounts for correlation between
    two noisy releases of the same outcome. Final observations have zero
    measurement noise and replace uncertainty, rather than being double counted.
    """
    def __init__(self, cal, params, lag=24):
        self.p, self.lag = params, lag
        m,v = scalar_calibration(cal,params)
        self.mean = np.r_[m, np.asarray(cal[-lag:][::-1],float)]
        assert len(self.mean)==lag+1
        self.cov = np.zeros((lag+1,lag+1)); self.cov[0,0]=v
        self.clock = 0; self.observations = 0

    def observe(self, issue_id, value, noise_variance, expected_lag):
        lag = self.clock-issue_id
        if lag != expected_lag or not 1 <= lag <= self.lag:
            raise ValueError('observation before/after its prescribed arrival')
        if not np.isfinite(value) or noise_variance < 0:
            raise ValueError('invalid measurement')
        v = self.cov[:,lag].copy()
        denom = float(self.cov[lag,lag]+noise_variance)
        if denom > 1e-14:
            self.mean += v*(value-self.mean[lag])/denom
            self.cov -= np.outer(v,v)/denom
            self.cov = .5*(self.cov+self.cov.T)
        self.observations += 1

    def forecast(self):
        return float(self.mean[0]), float(np.sqrt(max(1e-12,self.cov[0,0]+self.p.outcome_noise)))

    def advance(self):
        m,p,r = self.mean,self.cov,self.p.rho
        newm=np.empty_like(m); newm[0]=self.p.mean+r*(m[0]-self.p.mean)
        newm[1]=m[0];newm[2:]=m[1:-1]
        q=np.empty_like(p)
        q[0,0]=r*r*p[0,0]+self.p.innovation
        q[0,1]=q[1,0]=r*p[0,0]
        q[1,1]=p[0,0]+self.p.outcome_noise
        q[0,2:]=r*p[0,1:-1];q[2:,0]=q[0,2:]
        q[1,2:]=p[0,1:-1];q[2:,1]=q[1,2:]
        q[2:,2:]=p[1:-1,1:-1]
        self.mean,self.cov=newm,q
        self.clock+=1


def controlled_data(seed, rho, cfg):
    rng=np.random.default_rng(seed+cfg['state_seed_offset'])
    n=cfg['controlled_calibration_n']+cfg['controlled_test_n']
    state_noise,outcome_noise=cfg['latent_variance'],cfg['outcome_noise_variance']
    z=np.empty(n);z[0]=np.sqrt(state_noise)*rng.normal()
    innovations=rng.normal(size=n)
    for i in range(1,n):z[i]=rho*z[i-1]+np.sqrt(state_noise*(1-rho*rho))*innovations[i]
    y=z+np.sqrt(outcome_noise)*rng.normal(size=n)
    c=cfg['controlled_calibration_n']
    return y[:c],y[c:],Params(0.,rho,state_noise*(1-rho*rho),outcome_noise)


def forecast_distributions(cal,cal_releases,y,releases,cfg,true_params=None,scenario='independent',calibration_gap=0):
    fitted,fitlog=fit_params(cal)
    biases=np.mean(cal_releases-cal[:,None],axis=0)
    noise=np.maximum(1e-6,np.var(cal_releases-cal[:,None],axis=0))
    specs={'plugin_prior':(fitted,False,False), 'plugin_conditional':(fitted,True,False),
           'plugin_adaptive_bias':(fitted,True,True)}
    if true_params is not None:
        specs.update(oracle_prior=(true_params,False,False),oracle_conditional=(true_params,True,False))
    filters={name:DelayedFilter(cal,p,cfg['release_lags'][-1]) for name,(p,_,_) in specs.items()}
    for flt in filters.values():
        for _ in range(calibration_gap):flt.advance()
        flt.clock=0
    predictions={name:np.empty((len(y),2)) for name in specs}
    history=[];times=[]
    for t in range(len(y)):
        for stage,lag in enumerate(cfg['release_lags']):
            i=t-lag
            if i<0:continue
            for name,flt in filters.items():
                if stage==2:
                    flt.observe(i,float(y[i]),0.,lag)
                elif specs[name][1]:
                    if name.startswith('oracle'):
                        b=[.15,.03][stage]
                        if scenario=='release_bias_shift' and i>=int(len(y)*cfg['shock_fraction']):b+=cfg['release_bias']
                        var=[.65**2,.2**2][stage]
                    else:
                        b=float(biases[stage]);var=float(noise[stage])
                        if specs[name][2] and history:
                            recent=np.asarray(history[-cfg['bias_window']:])
                            prior=cfg['bias_prior_mass']
                            b=float((prior*biases[stage]+recent[:,stage].sum())/(prior+len(recent)))
                    flt.observe(i,float(releases[i,stage]-b),var,lag)
            if stage==2:
                history.append(releases[i].copy()-float(y[i]))
            times.append((t,i,stage,lag))
        for name,flt in filters.items():predictions[name][t]=flt.forecast();flt.advance()
    fitlog.update(rho=fitted.rho,mean=fitted.mean,innovation=fitted.innovation,outcome_noise=fitted.outcome_noise,calibration_gap=calibration_gap,
                  release_bias_1=float(biases[0]),release_bias_2=float(biases[1]),
                  release_variance_1=float(noise[0]),release_variance_2=float(noise[1]))
    return predictions,fitlog,times


def expected_score(mu,sd,b,alpha,support=None):
    return float(v3.expected_interval_score(mu,sd,b[0],b[1],alpha,support))


def score_gradient(mu,sd,b,alpha,support=None):
    p=v3.gaussian_tail_probabilities(mu,sd,b[0],b[1],support)
    return np.array([-1+2*p[0]/alpha,1-2*p[1]/alpha])


def hull(points):
    pts=sorted(set(map(tuple,np.asarray(points,float))))
    if len(pts)<=1:return np.asarray(pts,float)
    def cross(o,a,b):return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    low=[]
    for p in pts:
        while len(low)>=2 and cross(low[-2],low[-1],p)<=0:low.pop()
        low.append(p)
    high=[]
    for p in reversed(pts):
        while len(high)>=2 and cross(high[-2],high[-1],p)<=0:high.pop()
        high.append(p)
    return np.asarray(low[:-1]+high[:-1],float)


def optimize_score(points,mu,sd,alpha,support=None):
    """Convex expected interval score minimized over the 2D expert hull."""
    vertices=hull(points)
    if len(vertices)==1:return vertices[0].copy(),0.
    p0=0. if support is None else float(ndtr((support-mu)/sd))
    quant=mu+sd*ndtri(np.clip(p0+(1-p0)*np.array([alpha/2,1-alpha/2]),1e-14,1-1e-14))
    if len(vertices)>2:
        edges=np.roll(vertices,-1,axis=0)-vertices
        dif=quant-vertices
        cross=edges[:,0]*dif[:,1]-edges[:,1]*dif[:,0]
        if np.all(cross>=-1e-12):return quant,0.
    candidates=[]
    for j in range(len(vertices) if len(vertices)>2 else 1):
        a,b=vertices[j],vertices[(j+1)%len(vertices)];d=b-a
        def derivative(s):return float(score_gradient(mu,sd,a+s*d,alpha,support)@d)
        g0,g1=derivative(0.),derivative(1.)
        step=0. if g0>=0 else 1. if g1<=0 else float(brentq(derivative,0.,1.,xtol=1e-12))
        c=a+step*d;candidates.append((expected_score(mu,sd,c,alpha,support),c))
    _,best=min(candidates,key=lambda z:z[0])
    violation=max(0.,-float(np.min((np.asarray(points)-best)@score_gradient(mu,sd,best,alpha,support))))
    return best.copy(),violation


def decide_from_bank(expert_bank,reference,predictions,cfg,scale=1.,centers=None):
    n=len(reference);alpha=cfg['alpha']
    result={name+'_score':np.empty_like(reference) for name in predictions}
    result['plugin_local_score']=np.empty_like(reference)
    result['plugin_quantile_unrestricted']=np.empty_like(reference)
    if 'oracle_conditional' in predictions:result['oracle_quantile_unrestricted']=np.empty_like(reference)
    diagnostics=[]
    for t in range(n):
        points=expert_bank[t]
        support=-float(centers[t])/scale if centers is not None else None
        for name,dist in predictions.items():
            mu,sd=dist[t]
            chosen,kkt=optimize_score(points,mu,sd,alpha,support)
            result[name+'_score'][t]=chosen
            if name=='oracle_conditional':
                p0=0. if support is None else float(ndtr((support-mu)/sd))
                result['oracle_quantile_unrestricted'][t]=mu+sd*ndtri(np.clip(p0+(1-p0)*np.array([alpha/2,1-alpha/2]),1e-14,1-1e-14))
            if name=='plugin_adaptive_bias':
                old=reference[t]
                local=old+cfg['local_step']*(chosen-old)
                result['plugin_local_score'][t]=local
                p0=0. if support is None else float(ndtr((support-mu)/sd))
                result['plugin_quantile_unrestricted'][t]=mu+sd*ndtri(np.clip(p0+(1-p0)*np.array([alpha/2,1-alpha/2]),1e-14,1-1e-14))
                before=expected_score(mu,sd,old,alpha,support)
                after=expected_score(mu,sd,local,alpha,support)
                diagnostics.append({'clock':t,'signed_derivative':float(score_gradient(mu,sd,old,alpha,support)@(chosen-old)),
                    'predicted_score_change':after-before,'optimizer_kkt_violation':kkt,
                    'expert_endpoint_span':float(np.max(np.ptp(points,axis=0))),
                    'mean_endpoint_displacement':float(np.mean(abs(local-old)))})
    return result,diagnostics

