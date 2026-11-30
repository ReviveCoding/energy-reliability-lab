"""Same-information candidate expansion and finite-schedule label acquisition."""
from __future__ import annotations
import hashlib
import numpy as np
from common import LAB,load_module,normalize,packaged

old6=load_module('sentinel_v6_readonly_v8',LAB/'v6/market_signal/sentinel.py')
draw_observations=old6.draw_observations
empirical_bernstein_upper,audit_select=old6.empirical_bernstein_upper,old6.audit_select
forecast_hash=old6.forecast_hash
SCENARIOS=old6.SCENARIOS+('partial_law_shift','combined_prior_law_shift')
METHODS=('mature_baseline','spectral','stable_law_v5','agnostic_v5','supervised_all',
         'supervised_fit','label_prior_all','p0_only','current_marginal_fit',
         'current_marginal_all','sentinel_erm6','sentinel_eb6','sentinel_erm8','sentinel_eb8','sentinel_certified_erm8')


def worlds(cfg,operator):
    """Two additional worlds do not make the supplied p0 an exact Bayes rule."""
    A,p0,scenarios=old6.worlds(cfg,operator)
    part=cfg['partial_law_fraction'];combined=cfg['combined_law_fraction']
    prior=scenarios['prior_shift'];law=scenarios['same_events_law_shift']
    scenarios['partial_law_shift']=(1-part)*scenarios['stable']+part*law
    independent_shifted=prior.sum(1)[:,None]*prior.sum(0)[None]
    scenarios['combined_prior_law_shift']=(1-combined)*prior+combined*independent_shifted
    return A,p0,scenarios


def certified_erm_select(Q0,frozen,audit,delta,planned_checks,margin):
    """Empirical ranking within the unchanged simultaneous certified set.

    On the original uniform bound event any chosen member of this set improves
    the baseline by the required margin. This adds no new concentration theorem.
    """
    _,old=audit_select(Q0,frozen,audit,delta,planned_checks,margin,'eb')
    eligible=[row for row in old['bounds'] if row['upper'] < -margin]
    names=sorted(row['candidate'] for row in eligible)
    if not eligible:
        return Q0.copy(),dict(old,eligible_candidates=names,selection_rule='certified_set_empirical_risk')
    chosen=min(eligible,key=lambda row:(row['empirical_difference'],row['candidate']))
    return frozen[chosen['candidate']]['joint'].copy(),dict(old,selected=chosen['candidate'],upper=chosen['upper'],
        adopted=True,eligible_candidates=names,selected_empirical_difference=chosen['empirical_difference'],
        selection_rule='certified_set_empirical_risk')


def event_contract(event_counts,alpha):
    """Independent unlabeled stream only; fixed before fitting or auditing labels."""
    return normalize(np.asarray(event_counts,float)+alpha)


def with_contract(Q,r):
    """Preserve every final conditional prediction while sharing one event marginal."""
    Q=np.asarray(Q,float);r=np.asarray(r,float)
    if np.any(Q<=0) or np.any(r<=0):raise ValueError('Strictly positive support required')
    return r[:,None]*normalize(Q)


def freeze_pool(Q0,candidates):
    q0=normalize(Q0);frozen={}
    for name,Q in candidates.items():
        q=normalize(Q)
        if np.any(q<=0) or np.any(q0<=0):raise ValueError('Unbounded log loss')
        diff=np.log(q0/q)
        frozen[name]=dict(joint=Q.copy(),difference=diff,full_range=float(np.ptp(diff)))
    return frozen


def prepare_candidates(law_counts,p0,event_counts,fit,cfg,unsup=None):
    """Audit E and Y, test data, and world names are deliberately absent."""
    Ahat,raw,logs=old6.unsupervised(law_counts,p0,event_counts,cfg,1) if unsup is None else unsup
    r=event_contract(event_counts,cfg['smoothing']);Q0=with_contract(raw['mature_baseline'],r)
    original=old6.candidate_pool(raw['mature_baseline'],raw['spectral'],Ahat,fit,cfg)
    candidates={name:with_contract(item['joint'],r) for name,item in original.items()}
    original6=freeze_pool(Q0,candidates)
    pfit=normalize(np.bincount(fit[:,1],minlength=len(p0))+cfg['smoothing']) if len(fit) else p0.copy()
    candidates.update(p0_only=r[:,None]*p0[None],current_marginal_fit=r[:,None]*pfit[None])
    extended8=freeze_pool(Q0,candidates)
    if len(original6)!=6 or len(extended8)!=8:raise AssertionError('Union family changed')
    # Row scaling does not alter conditional loss or any original candidate direction.
    for name,item in original.items():
        if not np.allclose(normalize(item['joint']),normalize(original6[name]['joint']),rtol=0,atol=3e-15):
            raise AssertionError('Original conditional forecasts changed')
    return Q0,r,Ahat,{name:with_contract(Q,r) for name,Q in raw.items()},original6,extended8,logs


def decide(law_counts,p0,event_counts,current,cfg,unsup=None):
    """Fit/audit parity is permanent across every planned prefix."""
    fit=current[::2];audit=current[1::2];M=len(cfg['current_label_budgets'])
    Q0,r,Ahat,outputs,original6,extended8,logs=prepare_candidates(law_counts,p0,event_counts,fit,cfg,unsup)
    E,B=Q0.shape
    outputs['supervised_fit']=original6['supervised_fit']['joint'].copy()
    outputs['supervised_all']=with_contract(old6.smoothed_joint(current,E,B,cfg['smoothing']),r) if len(current) else Q0.copy()
    pall=normalize(np.bincount(current[:,1],minlength=B)+cfg['smoothing']) if len(current) else p0.copy()
    outputs['label_prior_all']=with_contract(Ahat*pall[None],r)
    outputs['p0_only']=extended8['p0_only']['joint'].copy()
    outputs['current_marginal_fit']=extended8['current_marginal_fit']['joint'].copy()
    outputs['current_marginal_all']=r[:,None]*pall[None]
    decisions={}
    for K,pool in ((6,original6),(8,extended8)):
        for mode in ('erm','eb'):
            name=f'sentinel_{mode}{K}'
            outputs[name],decisions[name]=audit_select(Q0,pool,audit,cfg['risk_delta'],M,cfg['minimum_gain'],mode)
            decisions[name].update(candidate_count=K,planned_checks=M,per_candidate_delta=cfg['risk_delta']/(K*M))
    name='sentinel_certified_erm8'
    outputs[name],decisions[name]=certified_erm_select(Q0,extended8,audit,cfg['risk_delta'],M,cfg['minimum_gain'])
    decisions[name].update(candidate_count=8,planned_checks=M,per_candidate_delta=cfg['risk_delta']/(8*M))
    if decisions[name]['adopted']!=decisions['sentinel_eb8']['adopted']:raise AssertionError('Certified-set adoption event changed')
    if decisions[name]['bounds']!=decisions['sentinel_eb8']['bounds']:raise AssertionError('Different audit bound bank')
    for Q in outputs.values():
        if not np.allclose(Q.sum(1),r,rtol=0,atol=3e-15):raise AssertionError('Common event contract violated')
    diagnostic=old6.identify_changes(law_counts,p0,current,cfg['identification_delta'],M)
    return outputs,dict(audit=decisions,event_contract=r.tolist(),event_contract_sha256=forecast_hash(r),
        fit_labels=len(fit),audit_labels=len(audit),unsupervised=logs,**diagnostic),{6:original6,8:extended8}


def required_labels(method,n):
    if method in ('mature_baseline','spectral','stable_law_v5','agnostic_v5','p0_only'):return 0
    if method in ('supervised_fit','current_marginal_fit'):return (n+1)//2
    return n


def evaluate(outputs,diag,pools,truth,test,meta,cfg):
    rows=[];audit_rows=[];costs=[];baseline=-float(np.sum(truth*np.log(normalize(outputs['mature_baseline']))))
    for name,Q in outputs.items():
        q=normalize(Q);loss=-float(np.sum(truth*np.log(q)));testloss=-float(np.log(q[test[:,0],test[:,1]]).mean())
        tree=old6.v5.tree_from_full(Q.reshape(cfg['release_events'],cfg['release_events'],cfg['target_bins']))
        coherence=old6.v5.coherence(tree);contract_error=float(np.max(abs(Q.sum(1)-np.asarray(diag['event_contract']))))
        if max(coherence,contract_error)>3e-12:raise AssertionError('Issued joint/tree incoherent')
        n=meta['current_label_budget'];used=required_labels(name,n);is_gate=name.startswith('sentinel_');is_eb=name.startswith('sentinel_eb') or name=='sentinel_certified_erm8'
        decision=diag['audit'].get(name,{});K=decision.get('candidate_count');coverage=None
        if is_eb and decision['bounds']:
            coverage=all(float(np.sum(truth*pools[K][b['candidate']]['difference']))<=b['upper']+1e-10 for b in decision['bounds'])
        fit_used=diag['fit_labels'] if is_gate or name in ('supervised_fit','current_marginal_fit') else used
        historical=0 if name in ('supervised_all','supervised_fit','current_marginal_fit','current_marginal_all') and n else meta['historical_labels_provided']
        if name in ('p0_only','current_marginal_fit','current_marginal_all'):historical=0
        row=dict(**meta,method=name,expected_log_loss=loss,test_log_loss=testloss,expected_difference=loss-baseline,
            current_labels_offered=n,current_labels_used=used,current_label_requests=used,incremental_label_units=used,
            actual_fit_labels=fit_used,actual_audit_labels=diag['audit_labels'] if is_gate else 0,
            historical_labels_required=historical,known_p0_contract=True,candidate_count=K,
            independent_unlabeled_events_required=meta['event_observations'],
            selected_candidate=decision.get('selected',name),adopted=decision.get('adopted'),selected_upper=decision.get('upper') if is_eb else None,
            all_candidate_bounds_cover_truth=coverage,max_coherence_error=coherence,max_event_contract_error=contract_error,
            prior_rejected=diag['prior_rejected'] if used==n and n else None,law_rejected=diag['law_rejected'] if used==n and n else None,
            test_labels_for_decisions=0,truth_for_decisions=False,forecast_sha256=forecast_hash(Q),event_contract_sha256=diag['event_contract_sha256'])
        for price in (.01,.1,1.):row['objective_label_price_'+format(price,'g').replace('.','_')]=loss+price*used/cfg['forecast_batch_size']
        rows.append(row)
        costs.append({k:row[k] for k in list(meta)+['method','current_labels_offered','current_labels_used','current_label_requests','incremental_label_units','actual_fit_labels','actual_audit_labels','historical_labels_required']})
        if is_eb:
            for bound in decision['bounds']:
                true_difference=float(np.sum(truth*pools[K][bound['candidate']]['difference']))
                audit_rows.append(dict(**meta,method=name,**bound,candidate_count=K,audit_labels=diag['audit_labels'],
                    per_candidate_delta=decision['per_candidate_delta'],planned_checks=decision['planned_checks'],
                    true_difference=true_difference,bound_covers_truth=true_difference<=bound['upper']+1e-10,evaluation_only=True))
    return rows,costs,audit_rows


def stop_acquisition(get_prefix,decider,budgets,cap,gate):
    """Next batch is requested only after previous batch's finite-schedule audit."""
    if cap not in budgets or cap<=0:raise ValueError('Cap must be a planned positive budget')
    trace=[];last=None
    for n in budgets:
        if n<=0 or n>cap:continue
        # Only a requested and fully returned prefix is exposed to the learner.
        current=get_prefix(n);outputs,diag,pools=decider(current);decision=diag['audit'][gate]
        trace.append(dict(requested_labels=n,received_labels=len(current),selected_candidate=decision['selected'],
            adopted=decision['adopted'],selected_upper=decision['upper'],candidate_count=decision['candidate_count']))
        last=(n,outputs[gate].copy(),decision,diag)
        if decision['adopted']:break
    if last is None:raise ValueError('No acquisition checks')
    return last,trace


def policy_record(Q,used,meta,cfg,truth,test,baseline,method,cap,adopted=None,upper=None,selected=None,trace=None):
    q=normalize(Q);loss=-float(np.sum(truth*np.log(q)))
    row=dict(**meta,method=method,cap=cap,expected_log_loss=loss,test_log_loss=-float(np.log(q[test[:,0],test[:,1]]).mean()),
        expected_difference=loss-baseline,current_label_requests=used,incremental_label_units=used,
        stopped_before_cap=bool(used<cap) if method.startswith('stop_') else None,adopted=adopted,selected_upper=upper,
        selected_candidate=selected or method,paid_but_abstained_labels=used if adopted is False else 0,
        historical_labels_required=meta.get('historical_labels_provided',0),known_p0_contract=True,
        independent_unlabeled_events_required=meta.get('event_observations',0),
        checks_performed=len(trace) if trace is not None else 0,forecast_sha256=forecast_hash(Q),
        current_joint_fixed=True,latency_modelled=False,total_cost_certificate=False,test_labels_for_decisions=0,truth_for_decisions=False)
    for price in (.01,.1,1.):row['objective_label_price_'+format(price,'g').replace('.','_')]=loss+price*used/cfg['forecast_batch_size']
    return row


def run_information(cfg,seeds,offset):
    rows=[];costs=[];details=[];audit_rows=[];policy_rows=[];policy_details=[]
    max_current=max(cfg['current_label_budgets']);event_n=cfg['event_budgets'][0];law_n=cfg['historical_per_class'][0]
    for seed in seeds:
      for oi,operator in enumerate(cfg['operators']):
        A,p0,scenarios=worlds(cfg,operator);E,B=A.shape
        hist_rng=np.random.default_rng(offset+seed+oi*100000+law_n)
        law_counts=np.stack([hist_rng.multinomial(law_n,A[:,y]) for y in range(B)],axis=1);paired={}
        for scenario,truth in scenarios.items():
            code=0 if scenario=='stable' else 1;poolseed=offset+seed+oi*1000000+law_n*20+code*30000000
            current=draw_observations(truth,max_current,poolseed+111);test=draw_observations(truth,cfg['test_samples'],poolseed+222)
            event_rng=np.random.default_rng(poolseed+333);events=event_rng.choice(E,size=event_n,p=truth.sum(1)/truth.sum())
            counts=np.bincount(events,minlength=E);unsup=old6.unsupervised(law_counts,p0,counts,cfg,1)
            common_meta=dict(operator=operator,scenario=scenario,seed=seed,law_samples_per_class=law_n,
                historical_labels_provided=law_n*B,event_observations=event_n,forecast_batch_size=cfg['forecast_batch_size'])
            cached={}
            for n in cfg['current_label_budgets']:
                result=decide(law_counts,p0,counts,current[:n],cfg,unsup);cached[n]=result;outputs,diag,pools=result
                meta=dict(**common_meta,current_label_budget=n);part,partcost,bounds=evaluate(outputs,diag,pools,truth,test,meta,cfg)
                rows.extend(part);costs.extend(partcost);audit_rows.extend(bounds)
                details.append(dict(**meta,diagnostics=diag,current_fit_audit_disjoint=True,
                    shared_event_contract_fixed_before_audit=True,unlabeled_events_independent_of_audit=True))
                if scenario!='stable' and n==0:paired[scenario]={name:forecast_hash(Q) for name,Q in outputs.items()}
            Qbase=cached[0][0]['mature_baseline'];base_loss=-float(np.sum(truth*np.log(normalize(Qbase))))
            policy_rows.append(policy_record(Qbase,0,common_meta,cfg,truth,test,base_loss,'no_query',0,False,0.,'baseline'))
            # Potential cohorts may be pre-generated by the evaluator, but each policy API
            # only requests a prefix; the policy cannot read cached future decisions.
            decider=lambda prefix:decide(law_counts,p0,counts,prefix,cfg,unsup)
            for cap in cfg['policy_caps']:
                stop_counts={}
                for K in (6,8):
                    gate=f'sentinel_eb{K}'
                    (n,Q,decision,diag),trace=stop_acquisition(lambda size:current[:size].copy(),decider,cfg['current_label_budgets'],cap,gate)
                    method=f'stop_eb{K}_cap{cap}'
                    policy_rows.append(policy_record(Q,n,common_meta,cfg,truth,test,base_loss,method,cap,
                        decision['adopted'],decision['upper'],decision['selected'],trace))
                    policy_details.append(dict(**common_meta,method=method,cap=cap,trace=trace,
                        further_labels_not_requested=max_current-n,finite_scheduled_union=True,poststop_fit_forbidden=True))
                    stop_counts[gate]=n
                gate='sentinel_certified_erm8'
                (n,Q,decision,diag),trace=stop_acquisition(lambda size:current[:size].copy(),decider,cfg['current_label_budgets'],cap,gate)
                if n!=stop_counts['sentinel_eb8']:raise AssertionError('Same eligibility produced a different stop time')
                method=f'stop_certified_erm8_cap{cap}'
                policy_rows.append(policy_record(Q,n,common_meta,cfg,truth,test,base_loss,method,cap,
                    decision['adopted'],decision['upper'],decision['selected'],trace))
                policy_details.append(dict(**common_meta,method=method,cap=cap,trace=trace,
                    further_labels_not_requested=max_current-n,finite_scheduled_union=True,poststop_fit_forbidden=True,
                    stop_labels_equal_minimum_upper=True))
                for name in ('sentinel_eb8','supervised_all','sentinel_certified_erm8'):
                    outputs,diag,_=cached[cap];d=diag['audit'].get(name,{})
                    method=f'fixed_eb8_n{cap}' if name=='sentinel_eb8' else f'fixed_certified_erm8_n{cap}' if name=='sentinel_certified_erm8' else f'fixed_supervised_n{cap}'
                    policy_rows.append(policy_record(outputs[name],cap,common_meta,cfg,truth,test,base_loss,method,cap,
                        d.get('adopted'),d.get('upper'),d.get('selected',name)))
        if paired['prior_shift']!=paired['same_events_law_shift']:raise AssertionError('Label-free worlds were distinguished')
      print(f'sentinel v8 seed={seed} done',flush=True)
    groups=['operator','law_samples_per_class','event_observations','current_label_budget','scenario']
    information=packaged(rows,groups,['mature_baseline','sentinel_eb6','sentinel_eb8','supervised_all','p0_only','sentinel_erm8'],
        ['expected_log_loss','test_log_loss','objective_label_price_0_1','current_labels_used'],decisions=details,costs=costs,audit=audit_rows)
    policies=packaged(policy_rows,['operator','scenario'],['no_query','stop_eb6_cap512','stop_eb8_cap512','stop_eb8_cap2048','fixed_eb8_n512','fixed_supervised_n512','fixed_eb8_n2048'],
        ['expected_log_loss','test_log_loss','objective_label_price_0_1','current_label_requests'],decisions=policy_details)
    return information,policies
