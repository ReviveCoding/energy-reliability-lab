"""Current-label adaptation, independent risk audit, and scheduled information access."""
from __future__ import annotations
import hashlib,math
import numpy as np
from scipy.stats import beta
from common import load_module,LAB,normalize,packaged
from offline import truth_tables
v5=load_module('online_v5_readonly_v6',LAB/'v5/market_signal/online.py')
SCENARIOS=('stable','prior_shift','same_events_law_shift')
METHODS=('mature_baseline','spectral','stable_law_v5','agnostic_v5','supervised_all','supervised_fit','label_prior_all','sentinel_erm','sentinel_eb')


def joint_counts(observations,E,B):
    out=np.zeros((E,B),int)
    if len(observations):np.add.at(out,(observations[:,0],observations[:,1]),1)
    return out


def smoothed_joint(observations,E,B,alpha):
    out=joint_counts(observations,E,B).astype(float)+alpha
    return out/out.sum()


def empirical_bernstein_upper(values,full_range,delta):
    """Maurer--Pontil (2009), Theorem 4, rescaled by a pre-audit known range."""
    x=np.asarray(values,float);n=len(x)
    if n<2:return None
    if full_range<0 or not 0<delta<1:raise ValueError('Invalid audit bound inputs')
    log=math.log(2/delta)
    return float(x.mean()+math.sqrt(2*x.var(ddof=1)*log/n)+7*full_range*log/(3*(n-1)))


def candidate_pool(Q0,Q1,Ahat,fit,cfg):
    E,B=Q0.shape
    if not len(fit):Qfit=Q0.copy();Qprior=Q0.copy()
    else:
        Qfit=smoothed_joint(fit,E,B,cfg['smoothing'])
        p=normalize(np.bincount(fit[:,1],minlength=B)+cfg['smoothing']);Qprior=Ahat*p[None]
    candidates={'spectral':Q1,'supervised_fit':Qfit}
    for a in cfg['candidate_shrinks']:candidates[f'current_shrink_{a:g}']=(1-a)*Q0+a*Qfit
    candidates['current_prior_fit']=Qprior
    # Computed over the whole finite outcome support before any audit labels are read.
    q0=normalize(Q0);frozen={}
    for name,Q in candidates.items():
        q=normalize(Q)
        if np.any(q<=0) or np.any(q0<=0):raise ValueError('Positive frozen forecasts required')
        diff=np.log(q0/q);frozen[name]=dict(joint=Q.copy(),difference=diff,full_range=float(np.ptp(diff)))
    return frozen


def audit_select(Q0,frozen,audit,delta,planned_checks,margin,mode):
    if mode not in ('erm','eb'):raise ValueError(mode)
    if len(audit)<2:return Q0.copy(),dict(selected='baseline',upper=0.,adopted=False,audit_labels=len(audit),bounds=[])
    options=[(0.,'baseline',Q0)];bounds=[];cell_delta=delta/(len(frozen)*planned_checks)
    for name,item in frozen.items():
        values=item['difference'][audit[:,0],audit[:,1]]
        upper=empirical_bernstein_upper(values,item['full_range'],cell_delta)
        bounds.append(dict(candidate=name,upper=upper,empirical_difference=float(values.mean()),range=item['full_range']))
        options.append((upper if mode=='eb' else float(values.mean()),name,item['joint']))
    score,name,Q=min(options,key=lambda x:(x[0],x[1]))
    if score>=-margin:score,name,Q=0.,'baseline',Q0
    return Q.copy(),dict(selected=name,upper=float(score),adopted=name!='baseline',audit_labels=len(audit),bounds=bounds)


def cp_arrays(k,n,alpha):
    k,n=np.broadcast_arrays(np.asarray(k,int),np.asarray(n,int));lo=np.zeros(k.shape);hi=np.ones(k.shape)
    positive=k>0;notfull=k<n
    lo[positive]=beta.ppf(alpha/2,k[positive],n[positive]-k[positive]+1)
    hi[notfull]=beta.ppf(1-alpha/2,k[notfull]+1,n[notfull]-k[notfull])
    return lo,hi


def identify_changes(law_counts,p0,current,delta,planned_checks):
    """Diagnostics only. Failure to reject never declares the old law valid."""
    E,B=law_counts.shape;counts=joint_counts(current,E,B);n=len(current)
    if not n:return dict(prior_rejected=False,law_rejected=False,identification='unresolved')
    prior_lo,prior_hi=cp_arrays(counts.sum(0),n,delta/(2*planned_checks*B))
    prior=bool(np.any((p0<prior_lo)|(p0>prior_hi)))
    alpha=delta/(4*planned_checks*E*B)
    old_lo,old_hi=cp_arrays(law_counts,law_counts.sum(0)[None],alpha)
    new_lo,new_hi=cp_arrays(counts,counts.sum(0)[None],alpha)
    law=bool(np.any((old_hi<new_lo)|(new_hi<old_lo)))
    label='both_rejected' if prior and law else 'prior_rejected' if prior else 'law_rejected' if law else 'unresolved'
    return dict(prior_rejected=prior,law_rejected=law,identification=label)


def unsupervised(law_counts,p0,event_counts,cfg,planned_checks):
    E,B=law_counts.shape;Ahat=(law_counts+1)/(law_counts.sum(0)[None]+E);Q0=Ahat*p0[None]
    p1,_=v5.old4.shrink_prior(p0,Ahat,event_counts,cfg,True);Q1=Ahat*p1[None]
    outputs={'mature_baseline':Q0,'spectral':Q1};logs={}
    for mode in ('stable','agnostic'):
        region=v5.JointSet(*v5.confidence_bounds(law_counts,event_counts,cfg['risk_delta']/planned_checks,mode=='agnostic'))
        alpha,info=v5.robust_gate(Q0,Q1,region,cfg['gate_alphas'],cfg['practical_margin'])
        outputs[mode+'_law_v5' if mode=='stable' else 'agnostic_v5']=(1-alpha)*Q0+alpha*Q1
        logs[mode]=dict(alpha=alpha,status=info['status'],empty=region.empty,lp_calls=region.calls)
        if mode=='agnostic' and alpha!=0:raise AssertionError('Agnostic impossibility violated')
    return Ahat,outputs,logs


def decide(law_counts,p0,event_counts,current,cfg,planned_checks,unsup=None):
    """No truth, test outcomes, future labels, or scenario name enters this API."""
    Ahat,outputs,logs=unsupervised(law_counts,p0,event_counts,cfg,planned_checks) if unsup is None else unsup
    outputs={k:v.copy() for k,v in outputs.items()};Q0=outputs['mature_baseline'];Q1=outputs['spectral'];E,B=Q0.shape
    fit=current[::2];audit=current[1::2];frozen=candidate_pool(Q0,Q1,Ahat,fit,cfg)
    outputs['supervised_fit']=frozen['supervised_fit']['joint'].copy()
    outputs['supervised_all']=smoothed_joint(current,E,B,cfg['smoothing']) if len(current) else Q0.copy()
    outputs['label_prior_all']=Ahat*normalize(np.bincount(current[:,1],minlength=B)+cfg['smoothing'])[None] if len(current) else Q0.copy()
    selected={}
    for mode in ('erm','eb'):
        outputs['sentinel_'+mode],selected[mode]=audit_select(Q0,frozen,audit,cfg['risk_delta'],planned_checks,cfg['minimum_gain'],mode)
    diagnostic=identify_changes(law_counts,p0,current,cfg['identification_delta'],planned_checks)
    return outputs,dict(unsupervised=logs,audit=selected,fit_labels=len(fit),audit_labels=len(audit),**diagnostic),frozen


def worlds(cfg,operator):
    priors,laws=truth_tables(cfg);p0=priors[0];p1=.2*p0+.8*p0[::-1];E=cfg['release_events']**2;B=cfg['target_bins']
    if operator=='weak_original':A=np.einsum('be,bf->efb',laws[0][0],laws[1][0]).reshape(E,B)
    elif operator=='strong_control':
        A=np.full((E,B),.2/E)
        for y in range(B):A[y,y]+=.8
    else:raise ValueError(operator)
    shifted=A*p1[None];r=shifted.sum(1)
    return A,p0,{'stable':A*p0[None],'prior_shift':shifted,'same_events_law_shift':r[:,None]*p0[None]}


def draw_observations(Q,n,seed):
    rng=np.random.default_rng(seed);r=Q.sum(1);r=r/r.sum();e=rng.choice(len(r),size=n,p=r);u=rng.random(n)
    q=normalize(Q);y=(u[:,None]>np.cumsum(q[e],axis=1)).sum(1);y=np.minimum(y,Q.shape[1]-1)
    return np.column_stack((e,y)).astype(int)


def scheduled_current(observations,time,delay,rate):
    """Only an arrived prefix is returned. Origins start at zero; no hidden reset."""
    arrived=max(0,time-delay+1)*rate;requested=(time+1)*rate
    if requested>len(observations):raise ValueError('Insufficient pre-generated cohort')
    return observations[:arrived].copy(),arrived,requested


def forecast_hash(Q):return hashlib.sha256(np.ascontiguousarray(Q).tobytes()).hexdigest()


def score_outputs(outputs,diag,frozen,truth,test,metadata,cfg,received,requested,expedited,planned_checks):
    rows=[];costs=[];baseline=-float(np.sum(truth*np.log(normalize(outputs['mature_baseline']))))
    true_diffs={name:float(np.sum(truth*item['difference'])) for name,item in frozen.items()}
    audit_bounds=diag['audit']['eb']['bounds'];all_bounds=all(true_diffs[d['candidate']]<=d['upper']+1e-10 for d in audit_bounds) if audit_bounds else None
    for method,Q in outputs.items():
        q=normalize(Q);expected=-float(np.sum(truth*np.log(q)));empirical=-float(np.log(q[test[:,0],test[:,1]]).mean())
        tree=v5.tree_from_full(Q.reshape(cfg['release_events'],cfg['release_events'],cfg['target_bins']));err=v5.coherence(tree)
        if err>3e-9:raise AssertionError('Issued joint/tree incoherent')
        labeled=method in ('supervised_all','supervised_fit','label_prior_all','sentinel_erm','sentinel_eb')
        required_received=(received+1)//2 if method=='supervised_fit' else received if labeled else 0
        required_requested=(requested+1)//2 if method=='supervised_fit' else requested if labeled else 0
        required_historical=0 if method in ('supervised_all','supervised_fit') and received else metadata['historical_labels_provided']
        label_units=required_requested*(2 if expedited else 1)
        record=dict(**metadata,method=method,expected_log_loss=expected,test_log_loss=empirical,expected_difference=expected-baseline,
            current_labels_offered=received,current_labels_used=required_received,current_label_requests=required_requested,
            historical_labels_required=required_historical,fit_labels=diag['fit_labels'] if labeled else 0,audit_labels=diag['audit_labels'] if method.startswith('sentinel') else 0,
            early_label_requests=required_requested if expedited else 0,incremental_label_units=label_units,
            objective_label_price_0_01=expected+.01*label_units/cfg['forecast_batch_size'],
            objective_label_price_0_1=expected+.1*label_units/cfg['forecast_batch_size'],
            objective_label_price_1=expected+label_units/cfg['forecast_batch_size'],
            max_coherence_error=err,test_samples=len(test),test_labels_for_decisions=0,truth_for_decisions=False,
            prior_rejected=diag['prior_rejected'] if labeled else None,law_rejected=diag['law_rejected'] if labeled else None,
            identification=diag['identification'] if labeled else 'no_current_labels',forecast_sha256=forecast_hash(Q),planned_checks=planned_checks,
            selected_candidate=diag['audit'][method.split('_')[-1]]['selected'] if method.startswith('sentinel') else method,
            adopted=diag['audit'][method.split('_')[-1]]['adopted'] if method.startswith('sentinel') else None,
            selected_upper=diag['audit']['eb']['upper'] if method=='sentinel_eb' else None,
            all_candidate_bounds_cover_truth=all_bounds if method=='sentinel_eb' else None)
        rows.append(record)
        costs.append({k:record[k] for k in list(metadata)+['method','current_labels_offered','current_labels_used','current_label_requests','early_label_requests','historical_labels_required','incremental_label_units']})
    return rows,costs


def run_information(cfg,seeds,offset):
    rows=[];costs=[];details=[];max_current=max(cfg['current_label_budgets']);M=len(cfg['current_label_budgets'])
    for seed in seeds:
      for oi,operator in enumerate(cfg['operators']):
        A,p0,scenarios=worlds(cfg,operator);E,B=A.shape
        for law_n in cfg['historical_per_class']:
            hist_rng=np.random.default_rng(offset+seed+oi*100000+law_n);law_counts=np.stack([hist_rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1)
            for event_n in cfg['event_budgets']:
                paired={}
                for scenario,truth in scenarios.items():
                    scenario_code=0 if scenario=='stable' else 1
                    poolseed=offset+seed+oi*1000000+law_n*20+scenario_code*30000000
                    current=draw_observations(truth,max_current,poolseed+111)
                    test=draw_observations(truth,cfg['test_samples'],poolseed+222)
                    event_rng=np.random.default_rng(poolseed+333);events=event_rng.choice(E,size=max(cfg['event_budgets']),p=truth.sum(1)/truth.sum())
                    counts=np.bincount(events[:event_n],minlength=E);unsup=unsupervised(law_counts,p0,counts,cfg,1)
                    for budget in cfg['current_label_budgets']:
                        outputs,diag,frozen=decide(law_counts,p0,counts,current[:budget],cfg,M,unsup)
                        meta=dict(operator=operator,law_samples_per_class=law_n,historical_labels_provided=law_n*B,event_observations=event_n,
                            current_label_budget=budget,scenario=scenario,seed=seed,forecast_batch_size=cfg['forecast_batch_size'])
                        part,partcost=score_outputs(outputs,diag,frozen,truth,test,meta,cfg,budget,budget,False,M);rows.extend(part);costs.extend(partcost)
                        details.append(dict(**meta,diagnostics=diag,current_fit_audit_disjoint=True,unlabeled_events_independent_of_audit=True))
                        if scenario!='stable' and budget==0:paired[scenario]={m:forecast_hash(Q) for m,Q in outputs.items()}
                if paired['prior_shift']!=paired['same_events_law_shift']:raise AssertionError('Unlabeled worlds distinguished without labels')
        print(f'sentinel panel v6 seed={seed} done',flush=True)
    groups=['operator','law_samples_per_class','event_observations','current_label_budget','scenario']
    return packaged(rows,groups,['mature_baseline','spectral','stable_law_v5','supervised_all','sentinel_erm'],
        ['expected_log_loss','test_log_loss','objective_label_price_0_1','current_labels_used'],decisions=details,costs=costs)


def run_timeline(cfg,seeds,offset):
    rows=[];costs=[];details=[];M=len(cfg['check_times']);last=max(cfg['check_times'])
    for seed in seeds:
      for oi,operator in enumerate(cfg['operators']):
        A,p0,scenarios=worlds(cfg,operator);E,B=A.shape;law_n=cfg['historical_per_class'][0]
        rng=np.random.default_rng(offset+seed+oi*100000+law_n);law_counts=np.stack([rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1)
        for rate in cfg['sentinel_rates']:
          for delay in cfg['label_delays']:
            for scenario,truth in scenarios.items():
                scenario_code=0 if scenario=='stable' else 1;poolseed=offset+seed+oi*1000000+scenario_code*30000000
                current=draw_observations(truth,(last+1)*max(cfg['sentinel_rates']),poolseed+111)
                test=draw_observations(truth,cfg['test_samples'],poolseed+222)
                events=draw_observations(truth,(last+1)*cfg['unlabeled_rate'],poolseed+333)[:,0]
                first_prior=None;first_law=None;first_adoption=None
                for time in cfg['check_times']:
                    arrived,n,requested=scheduled_current(current,time,delay,rate)
                    event_n=cfg['unlabeled_rate']*max(0,time-cfg['event_delay']+1);counts=np.bincount(events[:event_n],minlength=E)
                    outputs,diag,frozen=decide(law_counts,p0,counts,arrived,cfg,M)
                    if diag['prior_rejected'] and first_prior is None:first_prior=time
                    if diag['law_rejected'] and first_law is None:first_law=time
                    if diag['audit']['eb']['adopted'] and first_adoption is None:first_adoption=time
                    meta=dict(operator=operator,law_samples_per_class=law_n,historical_labels_provided=law_n*B,
                        sentinel_rate=rate,label_delay=delay,time=time,event_observations=event_n,scenario=scenario,seed=seed,forecast_batch_size=cfg['forecast_batch_size'])
                    part,partcost=score_outputs(outputs,diag,frozen,truth,test,meta,cfg,n,requested,delay<24,M);rows.extend(part);costs.extend(partcost)
                    details.append(dict(**meta,diagnostics=diag,arrived_prefix=n,requested_prefix=requested,future_labels_read=0,
                        fixed_current_joint_episode=True,oracle_change_point_reset=False))
                details.append(dict(operator=operator,sentinel_rate=rate,label_delay=delay,scenario=scenario,seed=seed,
                    first_prior_rejection=first_prior,first_law_rejection=first_law,first_eb_adoption=first_adoption,
                    censored_at=last,summary_record=True))
        print(f'sentinel timeline v6 seed={seed} done',flush=True)
    groups=['operator','sentinel_rate','label_delay','time','scenario']
    return packaged(rows,groups,['mature_baseline','spectral','stable_law_v5','supervised_all','sentinel_erm'],
        ['expected_log_loss','test_log_loss','objective_label_price_0_1','current_labels_used'],decisions=details,costs=costs)
