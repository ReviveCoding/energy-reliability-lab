"""DORM+ q=2 on interval-score subgradients, from Flaspohler et al. 2021.

Use final outcomes only, delay 24. None and recent-regret hints are explicit.
This is our reimplementation of the published update, not author software.
No new regret/coverage claim is made for the whole forecasting system.
"""
import numpy as np


def dormplus(bank,y,alpha,delay,optimistic=False):
    n,k,_=bank.shape
    bounds=np.empty((n,2));weights=np.empty((n,k))
    unnormalized=np.zeros(k);previous_hint=np.zeros(k);last=np.zeros(k)
    for clock in range(n):
        i=clock-delay
        arrived=np.zeros(k)
        if i>=0:
            lower,upper=bounds[i]
            derivative=np.array([-1+2/alpha*(y[i]<lower),1-2/alpha*(y[i]>upper)])
            gradient=bank[i]@derivative
            arrived=float(gradient@weights[i])-gradient
            last=arrived.copy()
        hint=min(clock+1,delay)*last if optimistic else np.zeros(k)
        unnormalized=np.maximum(0.,unnormalized+arrived+hint-previous_hint)
        previous_hint=hint.copy()
        total=float(unnormalized.sum())
        w=unnormalized/total if total>0 else np.full(k,1/k)
        weights[clock]=w;bounds[clock]=w@bank[clock]
    return bounds,weights
