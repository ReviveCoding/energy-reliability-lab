"""Delayed coherent tail calibration on a common, frozen reference bank.

The geometry component equals mean centered gradient error. It is not a
regret bound. A small fixed identity component identifies otherwise null tails.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


def geometry_matrix(issue, score_scale):
    j=(2/issue.alpha)*np.column_stack([issue.experts[:,0],-issue.experts[:,1]])
    j=j-j.mean(axis=0)
    return j.T@j/(len(j)*score_scale**2)


def make_features(issue, gaussian_tails, mean, sigma, support):
    q=np.asarray(gaussian_tails,float)
    p=np.array([q[0],max(0.,1-q.sum()),q[1]])
    mask=np.ones(3,dtype=bool)
    if support is not None:
        tol=64*np.finfo(float).eps*(1+abs(support)+abs(issue.lower))
        if issue.lower<=support+tol:mask[0]=False
    p=np.where(mask,np.maximum(p,1e-9),0.)
    p/=p.sum()
    x=np.array([1.,np.clip((issue.lower-mean)/sigma,-6,6)/3,
                np.clip((issue.upper-mean)/sigma,-6,6)/3,
                np.clip(np.log(sigma),-3,3)/3,float(support is not None),
                float(not mask[0]),np.clip((issue.upper-issue.lower)/sigma,0,12)/6])
    base=np.full(3,-1e300);base[mask]=np.log(p[mask])
    return x,base,mask


def probabilities(theta,x,base,mask):
    x=np.asarray(x);base=np.asarray(base);mask=np.asarray(mask)
    logits=base.copy();shift=x@theta
    logits[...,0]+=shift[...,0];logits[...,2]+=shift[...,1]
    logits=np.where(mask,logits,-1e300)
    return softmax(logits,axis=-1)


def objective(flat,x,base,mask,z,mat,ridge):
    theta=np.asarray(flat).reshape(x.shape[1],2)
    p=probabilities(theta,x,base,mask)
    err=p[:,[0,2]]-z
    applied=np.einsum('nij,nj->ni',mat,err)
    loss=float(np.mean(np.sum(err*applied,axis=1))+.5*ridge*np.sum(theta**2))
    dp=np.zeros_like(p);dp[:,[0,2]]=2*applied/len(x)
    dz=p*(dp-(dp*p).sum(axis=1,keepdims=True))
    grad=x.T@dz[:,[0,2]]+ridge*theta
    return loss,grad.ravel()


class TailCalibrator:
    def __init__(self,kind,cfg):
        if kind not in ('brier','geometry'):raise ValueError('unknown loss')
        self.kind,self.cfg=kind,cfg
        self.rows=deque(maxlen=cfg['tail_window'])
        self.theta=np.zeros((7,2))
        self.fit_calls=self.fit_rows=self.optimizer_iterations=self.function_evaluations=0
        self.accepted_fits=self.max_iteration_fits=0
        self.last_clock=-1
        self.geometry_fallbacks=0
        self.fit_log=[]

    def append(self,record,y,matured_at,clock):
        if matured_at>clock:raise ValueError('unmatured target')
        x,base,mask,mat,lo,hi,issued_at=record
        if issued_at>clock:raise ValueError('future issue')
        z=np.array([y<lo,y>hi],float)
        if not mask[0] and z[0]:raise ValueError('support contradiction')
        self.rows.append((x.copy(),base.copy(),mask.copy(),mat.copy(),z))

    def predict(self,x,base,mask):
        p=probabilities(self.theta,x,base,mask)
        return p[[0,2]]

    def fit(self,clock):
        if len(self.rows)<self.cfg['tail_minimum']:return
        x,base,mask,raw,z=map(np.asarray,zip(*self.rows))
        if self.kind=='brier':mat=np.broadcast_to(np.eye(2),(len(x),2,2)).copy()
        else:
            trace=float(np.trace(raw,axis1=1,axis2=2).mean())
            if trace<=1e-12:
                mat=np.broadcast_to(np.eye(2),(len(x),2,2)).copy();self.geometry_fallbacks+=1
            else:
                floor=self.cfg['geometry_identity_fraction']
                mat=(1-floor)*raw*(2/trace)+floor*np.eye(2)[None]
        args=(x,base,mask,z,mat,self.cfg['tail_ridge'])
        start=objective(self.theta.ravel(),*args)[0]
        opt=minimize(objective,self.theta.ravel(),args=args,jac=True,method='L-BFGS-B',
                     options={'maxiter':self.cfg['tail_maxiter'],'ftol':1e-10,'gtol':1e-6})
        valid=np.isfinite(opt.fun) and np.isfinite(opt.x).all() and opt.fun<=start+1e-12
        if valid:self.theta=opt.x.reshape(7,2).copy();self.accepted_fits+=1
        self.fit_calls+=1;self.fit_rows+=len(x);self.optimizer_iterations+=int(opt.nit)
        self.function_evaluations+=int(opt.nfev);self.max_iteration_fits+=int(opt.status==1)
        self.last_clock=clock
        self.fit_log.append(dict(clock=clock,n_rows=len(x),start_loss=start,end_loss=float(opt.fun),
                                 accepted=bool(valid),converged=bool(opt.success),iterations=int(opt.nit),
                                 function_evaluations=int(opt.nfev),status=int(opt.status)))


def frozen_record(issue,features,score_scale):
    x,base,mask=features
    return (x.copy(),base.copy(),mask.copy(),geometry_matrix(issue,score_scale),
            issue.lower,issue.upper,issue.issue_id)
