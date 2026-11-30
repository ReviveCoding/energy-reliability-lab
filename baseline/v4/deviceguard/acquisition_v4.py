"""Timestamped counterfactual sensor acquisition. No future target purchase.

Ranking uses observed metadata, public covariance and source contracts only.
Actual current sensor readings enter inference only after an eligible purchase.
"""
from __future__ import annotations
import numpy as np
from methods import random,moments,features,transform,losses,true_covariance

def conditional_query(observed,age,ch,noise_variance):
    """Target/current conditional moments given one old measurement.

    This is exact for the assumed joint Gaussian covariance, not a claim that
    public covariance is correct in the private population.
    """
    S=ch['S'];j=ch['lead'];mu=ch['mu'];m,v=moments(observed,age,ch)
    expected=np.full_like(observed,mu);cov=np.full_like(observed,S[0,j]);denom=np.full_like(observed,S[j,j]+noise_variance)
    for si in range(2):
        k=(j+age[si]).astype(int);oldvar=S[k,k]+ch['normal_r' if si==0 else 'stale_r']
        expected[si]=mu+S[j,k]/oldvar*(observed[si]-mu)
        cov[si]-=S[0,k]*S[j,k]/oldvar;denom[si]-=S[j,k]**2/oldvar
    assert np.all(denom>0)
    gain=cov/denom;reduction=cov*gain
    return m,expected,gain,reduction

def pick_greedy(scores,costs,eligible,budget,priority):
    """Ratio heuristic, exact budget due to an always-eligible cost-one source."""
    ns,n=scores.shape;order=np.lexsort((np.broadcast_to(priority,(ns,n)).ravel(),-np.where(eligible,scores/np.asarray(costs)[:,None],-np.inf).ravel()))
    chosen=np.full(n,-1,dtype=int);spent=0
    for pos in order:
        source,i=divmod(int(pos),n)
        if chosen[i]>=0 or not eligible[source,i] or spent+costs[source]>budget:continue
        chosen[i]=source;spent+=costs[source]
        if spent==budget:break
    assert spent==budget
    return chosen

def rank_fast(score,budget,priority):
    n=np.asarray(score).size;order=np.lexsort((priority,-np.asarray(score).ravel()));selected=np.full(n,-1,int);selected[order[:budget]]=0
    return selected

def acquire(seed,ci,data,ch,w,trans,c):
    ac=c['acquisition'];shape=data.observed.shape;n=data.observed.size;src=ac['sources'];costs=np.array([s['cost'] for s in src],int)
    rng=random(seed,9000+ci,c);priority=rng.random(n)
    remote=rng.random(n)<src[1]['remote_fraction'];delay=np.stack([np.full(n,src[0]['arrival_delay']),np.where(remote,src[1]['arrival_delay_remote'],src[1]['arrival_delay_local'])])
    cutoff=np.broadcast_to(data.cutoff,shape).ravel();target=np.broadcast_to(data.target_time,shape).ravel();arrival=cutoff[None,:]+delay
    deadline=cutoff+ac['deadline_after_cutoff'];eligible=arrival<=deadline[None,:]
    assert np.all(cutoff<target) and np.all(eligible[0])
    mean,var=moments(data.observed,data.age,ch);calvar=var*ch['calibration'][:,None,None,None]
    query=[conditional_query(data.observed,data.age,ch,s['noise_sd']**2) for s in src]
    # Covariance oracle knows parameters only. No realized target or residual.
    oracle={'kind':'empirical_covariance','S':true_covariance(data.family,c),'mu':0.,'lead':c['forecast_lead'],
      'normal_r':c['observation']['normal_noise_sd']**2,'stale_r':c['observation']['stale_noise_sd']**2}
    true_query=[conditional_query(data.observed,data.age,oracle,s['noise_sd']**2) for s in src]
    scores=np.stack([q[3].ravel() for q in query])*c['population']['public_weather_beta']**2
    true_scores=np.stack([q[3].ravel() for q in true_query])*c['population']['public_weather_beta']**2
    # Potential readings are simulation draws. Only selected eligible readings
    # are given to the predictor; scoring and selection cannot access them.
    readings=[np.broadcast_to(data.current,shape)+s['noise_sd']*rng.normal(size=shape) for s in src]
    ex,ey=transform(features(data,mean),data.y,trans);base,_,basepred=losses(w,ex,ey);rows=[];ledger=[]
    for frac in ac['budget_units_per_case']:
        budget=int(np.floor(frac*n));periodic=np.full(n,-1,int);periodic[np.floor(np.arange(budget)*n/budget).astype(int)]=0
        choices={'none':np.full(n,-1,int),'periodic':periodic,'age':rank_fast(data.age,budget,priority),
          'variance':rank_fast(calvar,budget,priority),'expected_gain':pick_greedy(scores,costs,eligible,budget,priority),
          'oracle_covariance_greedy':pick_greedy(true_scores,costs,eligible,budget,priority)}
        choices['placebo']=choices['expected_gain'].copy()
        for policy in ac['policies']:
            choice=choices[policy];selected=choice>=0;ix=np.flatnonzero(selected);sources=choice[selected]
            updated=mean.copy()
            if policy not in ('none','placebo'):
                for si in range(len(src)):
                    mask=(choice==si).reshape(shape);_,expect,gain,_=query[si]
                    new=mean+gain*(readings[si]-expect);updated[mask]=new[mask]
            xx,yy=transform(features(data,updated),data.y,trans);met,_,pred=losses(w,xx,yy)
            if policy=='placebo':assert np.array_equal(pred,basepred)
            actual_cost=int(costs[sources].sum());assert actual_cost==(0 if policy=='none' else budget)
            assert np.all(arrival[sources,ix]<=deadline[ix]);assert len(ix)==len(set(ix.tolist()))
            delta=arrival[sources,ix]-deadline[ix];overlap=np.sum(selected&(choices['variance']>=0))
            rows.append({'seed':seed,'condition':c['conditions'][ci],'budget_per_case':frac,'policy':policy,
              'decision_cases':n,'budget':budget,'actual_cost':actual_cost,'purchases':len(ix),
              'fast_purchases':int(np.sum(sources==0)),'slow_purchases':int(np.sum(sources==1)),
              'slow_actions_blocked_by_deadline':int(np.sum(~eligible[1])),
              'duplicate_case_purchases':0,'late_purchases':int(np.sum(delta>0)),
              'latest_arrival_minus_deadline':float(delta.max()) if len(ix) else 0.,
              'same_actions_as_variance':bool(np.array_equal(choice,choices['variance'])),
              'same_actions_as_expected_gain':bool(np.array_equal(choice,choices['expected_gain'])),
              'case_overlap_with_variance':float(overlap/max(len(ix),1)),
              'mean_model_implied_benefit':float(scores[sources,ix].sum()/n) if len(ix) and policy!='placebo' else 0.,
              'mse_change_from_none':met['mse_mean']-base['mse_mean'],**met})
            # Small reproducible event examples, not a misleading full ledger.
            for pos in ix[:12]:
                s=int(choice[pos]);state,hh,window,case=np.unravel_index(int(pos),shape)
                ledger.append({'seed':seed,'condition':c['conditions'][ci],'budget_per_case':frac,'policy':policy,
                  'example_only':True,'state':('normal','stale','missing')[state],'household_id':data.ids[hh],
                  'window':window,'case':case,'source':src[s]['name'],'measurement_time':int(cutoff[pos]),
                  'arrival_time':float(arrival[s,pos]),'deadline':float(deadline[pos]),'target_time':int(target[pos]),
                  'cost':int(costs[s]),'reveals_new_information':policy!='placebo'})
    return rows,ledger
