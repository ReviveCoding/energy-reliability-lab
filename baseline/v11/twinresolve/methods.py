"""Delayed issued-forecast tail offsets with native-unit pinball loss.

No coverage or delayed-regret theorem is claimed. All calibration outcomes
must belong to a forecast actually issued at least24 clocks earlier.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import sys,importlib.util
sys.dont_write_bytecode=True
from pathlib import Path
from collections import deque
import numpy as np
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v10/twinresolve'))
import bridge
import core as oldcore
import data as olddata
future9,v4=bridge.future9,bridge.v4

def projected(raw,support):
    supported=np.maximum(raw,np.asarray(support)[:,None])
    return np.sort(supported,axis=1)

def issued_base(dist,alpha,support):
    return np.stack([oldcore.direct_quantiles(mu,sd,alpha,None if np.isneginf(support[i]) else support[i]) for i,(mu,sd) in enumerate(dist)])

def feature_matrix(dist,releases,cal,cfg):
    n=len(dist);ref=max(float(np.nanstd(cal)),1e-6)
    z=np.zeros((n,3));z[:,0]=1.;z[:,1]=np.clip(np.log(dist[:,1]/ref),-2.,2.)/2
    for t in range(n):
        i=t-cfg['release_lags'][0]
        if i>=0 and np.isfinite(releases[i,0]):z[t,2]=np.clip((releases[i,0]-dist[i,0])/max(dist[i,1],1e-6),-3.,3.)/3
    return z

def pinball(y,q,taus=np.array([.1,.9])):
    r=np.asarray(y)[:,None]-q
    return np.maximum(taus*r,(taus-1)*r)

def offset_objective(theta,q,s,z,y,support,penalty,cap):
    k=z.shape[1];beta=np.asarray(theta).reshape(2,k)
    unbounded=z@beta.T;offset=np.clip(unbounded,-cap,cap)
    raw=q+s[:,None]*offset;supported=np.maximum(raw,support[:,None]);swap=supported[:,0]>supported[:,1]
    ordered=np.sort(supported,axis=1)
    value=float(pinball(y,ordered).sum(axis=1).mean())
    grad_sorted=((y[:,None]<ordered).astype(float)-np.array([.1,.9]))/len(y)
    grad_supported=grad_sorted.copy();grad_supported[swap]=grad_sorted[swap,::-1]
    active=(raw>support[:,None])&(abs(unbounded)<cap)
    grad_beta=((grad_supported*active*s[:,None]).T@z)
    ridge=np.r_[1.,np.full(k-1,10.)]
    value+=float(penalty*np.sum(beta*beta*ridge))
    grad_beta+=2*penalty*beta*ridge
    return value,grad_beta.reshape(-1)

def fit_offsets(q,s,z,y,support,penalty,cap,previous):
    k=z.shape[1];zero=np.zeros(2*k);bound=[(-cap,cap)]+[(-cap/2,cap/2)]*(k-1)
    fun=lambda theta:offset_objective(theta,q,s,z,y,support,penalty,cap)
    res=minimize(fun,previous,method='L-BFGS-B',jac=True,bounds=bound*2,
      options={'maxiter':80,'maxls':40,'ftol':1e-10,'gtol':1e-7})
    choices=[(fun(zero)[0],zero),(fun(previous)[0],previous)]
    if np.isfinite(res.fun) and np.isfinite(res.x).all():choices.append((float(res.fun),res.x))
    loss,beta=min(choices,key=lambda pair:pair[0]);reference=fun(zero)[0]
    assert loss<=reference+1e-10
    return beta.copy(),dict(success=bool(res.success),status=int(res.status),iterations=int(res.nit),
      objective=float(loss),zero_objective=float(reference),accepted_zero=bool(np.array_equal(beta,zero)),
      kkt_or_global_optimality_claimed=False)

def online_offsets(base,sd,z,y,support,cfg,penalty,conditional=False):
    n=len(y);zz=z if conditional else z[:,:1];k=zz.shape[1]
    beta=np.zeros(2*k);output=base.copy();history=deque(maxlen=cfg['calibration_window']);logs=[]
    delay=cfg['release_lags'][-1];warm=cfg['warmup_origins'];last_fit=-10**9;maxlatest=-1
    for t in range(n):
        i=t-delay
        if i>=warm and np.isfinite(y[i]):history.append(i);maxlatest=i
        if len(history)>=cfg['calibration_minimum'] and t-last_fit>=cfg['offset_refit_period']:
            ix=np.array(history,dtype=int)
            assert ix.max()+delay<=t and ix.min()>=warm
            beta,diag=fit_offsets(base[ix],sd[ix],zz[ix],y[ix],support[ix],penalty,cfg['offset_cap'],beta)
            logs.append(dict(clock=t,latest_matured_issue=int(ix.max()),earliest_matured_issue=int(ix.min()),
              n_matured=len(ix),beta=beta.tolist(),**diag));last_fit=t
        raw=base[t]+sd[t]*np.clip(zz[t]@beta.reshape(2,k).T,-cfg['offset_cap'],cfg['offset_cap'])
        output[t]=projected(raw[None,:],support[t:t+1])[0]
    return output,logs

def empirical(base,dist,y,support,cfg,history=None,strength=1.):
    out=base.copy();hist=deque([] if history is None else map(float,history),maxlen=cfg['calibration_window'])
    for t,(mu,sd) in enumerate(dist):
        i=t-cfg['release_lags'][-1]
        if i>=cfg['warmup_origins'] and np.isfinite(y[i]):hist.append(float((y[i]-dist[i,0])/dist[i,1]))
        if len(hist)>=cfg['calibration_minimum']:
            b=mu+sd*np.quantile(hist,[.1,.9]);b=np.maximum(b,support[t]);out[t]=base[t]+strength*(b-base[t])
    return out

def compute_case(cal,y,scale,centers,releases,cr,cfg,variants,params=None):
    if params is None:
        p1,l1=oldcore.fit_latent(cal,cfg['latent_maxiter']);p2,l2=oldcore.fit_ar1(cal)
        params={'latent':p1,'ar1':p2};fits=[l1,l2]
    else:fits=[]
    pred,_,timing=oldcore.distributions(cal,cr,y,releases,cfg,params)
    assert all(t-i==lag for t,i,stage,lag in timing)
    sup=np.full(len(y),-np.inf) if centers is None else -np.asarray(centers)/scale
    direct={name:issued_base(dist,cfg['alpha'],sup) for name,dist in pred.items()}
    history,histlogs=oldcore.historical_errors(cal,cr,cfg)
    bounds={'latent_direct':direct['latent'],'ar1_direct':direct['ar1']}
    for name in ['latent','ar1']:
        bounds[name+'_calibrated_v10']=empirical(direct[name],pred[name],y,sup,cfg,history[name],.5)
    bounds['latent_empirical_issued']=empirical(direct['latent'],pred['latent'],y,sup,cfg)
    native_centers=np.zeros(len(y)) if centers is None else np.asarray(centers)
    yn=y*scale+native_centers;qn=direct['latent']*scale+native_centers[:,None];sn=pred['latent'][:,1]*scale
    support_native=np.full(len(y),-np.inf) if centers is None else np.zeros(len(y))
    z=feature_matrix(pred['latent'],releases,cal,cfg);logs=[]
    native_reference=max(float(np.nanstd(cal))*scale,1e-6)
    fitted_cache={}
    for name,variant in variants.items():
        if variant['kind']=='zero':bounds[name]=direct['latent'].copy();continue
        key=(variant['kind'],variant['penalty_rate'])
        if key not in fitted_cache:
            fitted_cache[key]=online_offsets(qn,sn,z,yn,support_native,cfg,variant['penalty_rate']*native_reference,variant['kind']=='conditional')
        result,diag=fitted_cache[key]
        bounds[name]=(result-native_centers[:,None])/scale
        logs.extend(dict(method=name,penalty_native=variant['penalty_rate']*native_reference,**r) for r in diag)
    for b in bounds.values():
        assert np.isfinite(b).all() and np.all(b[:,0]<=b[:,1])
        if centers is not None:assert np.min(b-sup[:,None])>=-1e-10
    return bounds,pred,logs,fits+histlogs

def metrics(y,b,alpha,scale,centers):
    out=oldcore.metrics(y,b,alpha,scale,centers)
    valid=np.isfinite(y);yy=y[valid];bb=b[valid]
    low=np.maximum(bb[:,0]-yy,0)*scale;upper=np.maximum(yy-bb[:,1],0)*scale
    out.update(lower_tail_penalty=float(2/alpha*low.mean()),upper_tail_penalty=float(2/alpha*upper.mean()),
      mean_total_miss_distance=float((low+upper).mean()))
    np.testing.assert_allclose(out['mean_interval_score'],out['mean_width']+out['lower_tail_penalty']+out['upper_tail_penalty'],rtol=1e-11,atol=1e-11)
    return out
