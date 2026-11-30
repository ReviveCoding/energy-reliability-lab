"""DeviceGuard v6. Fixed DP predictor, oracle ranking diagnostics, paid sentinel.

Learner functions never receive the scenario label or true process parameters.
All old versions are read-only dependencies. Target sentinel itself is not DP.
"""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_k]='1'
import sys
sys.dont_write_bytecode=True
import copy, hashlib, importlib.util, json
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('deviceguard_v5_readonly',PROJECT/'v5/deviceguard/methods.py')
v5=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v5;spec.loader.exec_module(v5)
v4=v5.v4
random,moments,features,transform,losses=v5.random,v5.moments,v5.features,v5.transform,v5.losses


def generated(seed,tag,n,family,private,test,c,response):
    data=v5.generate(seed,tag,n,family,'standard',private,test,c,response['interaction'])
    data.ids=[x.replace('v5_','v6_') for x in data.ids]
    if private and response['null_target_weather']:
        data.y=data.y-(c['population']['private_weather_beta']+response['interaction']*data.base[...,3])*data.weather
    return data


def true_channel(family,c):
    """Oracle covariance under the declared stationary Gaussian DGP only."""
    pc=c['processes'];L=c['maximum_covariance_lag'];lag=np.arange(L+1)
    if family=='ar1':rho=pc['ar1_rho']**lag
    elif family=='seasonal':
        f=pc['seasonal_variance_fraction']
        rho=f*np.cos(2*np.pi*lag/pc['seasonal_period'])+(1-f)*pc['seasonal_noise_rho']**lag
    elif family=='ar2':
        a,b=pc['ar2_phi1'],pc['ar2_phi2'];rho=np.ones(L+1);rho[1]=a/(1-b)
        for i in range(2,L+1):rho[i]=a*rho[i-1]+b*rho[i-2]
    else:raise ValueError(family)
    S=rho[np.abs(lag[:,None]-lag[None,:])]
    return {'kind':'oracle_true','S':S,'mu':0.,'lead':c['forecast_lead'],
            'normal_r':c['observation']['normal_noise_sd']**2,'stale_r':c['observation']['stale_noise_sd']**2}


def true_response(data,trans,c,response):
    beta=c['population']['private_weather_beta']+response['interaction']*data.base[...,3]
    if response['null_target_weather']:beta=np.zeros_like(beta)
    return np.broadcast_to(beta/trans['target_sd'],data.observed.shape)


def strata(data):
    shape=data.observed.shape
    phase=np.broadcast_to(np.arange(shape[-1])//6,shape)
    return phase+4*np.arange(3)[:,None,None,None]


def sentinel_plan(seed,tag,data,qd,c):
    """Uniform eligible case within each household/source/state/quadrant.

    This function reads only dimensions, state/calendar metadata and eligibility.
    Inclusion probabilities are recorded; observation values and labels are not read.
    """
    rng=random(seed,tag,c);groups=strata(data);shape=groups.shape;plan=[]
    for h in range(shape[1]):
        for s in range(len(qd['query'])):
            eligible=qd['eligible'][s].reshape(shape)
            for g in range(12):
                state=g//4;idx=np.argwhere((groups[state,h]==g)&eligible[state,h])
                if not len(idx):continue
                w,t=idx[int(rng.integers(len(idx)))];pos=int(np.ravel_multi_index((state,h,int(w),int(t)),shape))
                plan.append({'household_index':h,'household_id':data.ids[h],'source':s,'group':g,
                    'state':state,'window':int(w),'case':int(t),'position':pos,
                    'selection_probability':1./len(idx),'eligible_cases_in_stratum':len(idx)})
    return plan


def baseline_prediction(data,ch,w,trans):
    m,_=moments(data.observed,data.age,ch)
    x,y=transform(features(data,m),data.y,trans)
    pred=np.einsum('shwtd,d->shwt',x,w)
    return m,pred,y


def observe_sentinel(data,ch,w,trans,qd,plan,households,label_cost,c):
    """Only assigned outcomes/readings enter utility estimates or cost counts."""
    m,base,y=baseline_prediction(data,ch,w,trans);sensitivity=v5.sensitivity(data,w,trans)
    household=np.full((households,2,12),np.nan);selected=[];target_labels=set();query_cost=0.
    costs=np.array([s['cost'] for s in c['acquisition']['sources']])
    for item in plan:
        h=item['household_index']
        if h>=households:continue
        s=item['source'];pos=item['position'];idx=np.unravel_index(pos,m.shape)
        assert qd['eligible'][s,pos]
        q=qd['query'][s];innovation=qd['readings'][s][idx]-q[1][idx]
        change=sensitivity[idx]*q[2][idx]*innovation
        actual=float(2*(y[idx[1:]]-base[idx])*change-change*change)
        household[h,s,item['group']]=actual
        target_labels.add((h,item['window'],item['case']));query_cost+=float(costs[s])
        selected.append({**item,'gain':actual,'query_cost':float(costs[s]),'measurement_time':int(qd['cutoff'][pos]),
            'arrival_time':float(qd['arrival'][s,pos]),'deadline':float(qd['deadline'][pos]),
            'target_time':int(qd['target'][pos])})
    estimates=np.zeros((2,12));lower=np.zeros((2,12));counts=np.zeros((2,12),int);diags=[]
    for s in range(2):
        for g in range(12):
            values=household[:,s,g];values=values[np.isfinite(values)];n=len(values);counts[s,g]=n
            mean=float(values.mean()) if n else 0.
            se=float(values.std(ddof=1)/np.sqrt(n)) if n>=2 else float('nan')
            lo=mean-float(student_t.ppf(.95,n-1))*se if n>=2 else -float('inf')
            estimates[s,g]=mean;lower[s,g]=lo
            diags.append({'source':s,'group':g,'households':n,'mean_gain':mean,'standard_error':se,
                          'pointwise_t_lower':lo,'negative_mean':mean<0})
    receipt={'query_cost':query_cost,'unique_labels':len(target_labels),'label_unit_cost':float(label_cost),
             'label_cost':float(label_cost*len(target_labels)),'total_upfront_cost':query_cost+label_cost*len(target_labels),
             'queries':len(selected),'households':households,
             'late_queries':sum(x['arrival_time']>x['deadline'] for x in selected)}
    assert receipt['late_queries']==0
    digest=hashlib.sha256(estimates.tobytes()+lower.tobytes()+counts.tobytes()).hexdigest()
    return {'mean':estimates,'lower':lower,'counts':counts,'receipt':receipt,'diagnostics':diags,
            'queries':selected,'digest':digest}


def score_inputs(data,ch,w,trans,qd,public_mean,public_lower,source_sentinel,target_sentinel):
    """Deployable ranking inputs; no condition tag or true parameters accepted."""
    s=v5.sensitivity(data,w,trans).ravel();dv=np.stack([q[3].ravel() for q in qd['query']])
    group=strata(data).ravel();oldgroup=v5.group_index(data).ravel()
    return {'sensitivity_optional':dv*s[None]**2,
            'public_signed_optional':public_mean[:,oldgroup],
            'public_lcb_optional':public_lower[:,oldgroup],
            'source_sentinel_signed':source_sentinel['mean'][:,group],
            'source_sentinel_lcb':source_sentinel['lower'][:,group],
            'target_sentinel_signed':target_sentinel['mean'][:,group],
            'target_sentinel_lcb':target_sentinel['lower'][:,group]}


def actions(scores,qd,costs,cap,price,upfront,budget_basis):
    available=float(cap)-float(upfront) if budget_basis=='total_cap' else float(cap)
    if available < -1e-9:return None
    budget=int(np.floor(max(0.,available)));costs=np.asarray(costs);n=scores.shape[1]
    chosen=np.full(n,-1,int)
    if budget==0:return chosen
    # Exact optional v5 greedy order with all guaranteed-rejected entries
    # removed up front. This does not approximate the policy or tune scores.
    eligible=qd['eligible']&(scores-price*costs[:,None]>0)
    positions=np.flatnonzero(eligible)
    ratios=(scores/costs[:,None]).ravel()[positions]
    order=np.lexsort((np.broadcast_to(qd['priority'],scores.shape).ravel()[positions],-ratios))
    spent=0
    for pos in positions[order]:
        source,case=divmod(int(pos),n)
        if chosen[case]>=0 or spent+costs[source]>budget:continue
        chosen[case]=source;spent+=int(costs[source])
        if spent==budget:break
    assert spent<=budget
    return chosen


def evaluate(data,ch,w,trans,qd,choice,c,update_query=None,cache=None):
    if cache is None:
        mean,base,y=baseline_prediction(data,ch,w,trans)
        derivative=v5.sensitivity(data,w,trans)
    else:mean,base,y,derivative=cache
    shape=mean.shape;pred=base.copy()
    costs=np.array([s['cost'] for s in c['acquisition']['sources']]);selected=np.flatnonzero(choice>=0)
    query=qd['query'] if update_query is None else update_query
    for s,q in enumerate(query):
        mask=(choice==s).reshape(shape)
        delta=q[2]*(qd['readings'][s]-q[1])
        pred[mask]=base[mask]+derivative[mask]*delta[mask]
    error2=(pred-y[None])**2;household=error2.mean(axis=(2,3));state=household.mean(axis=1)
    met={'mse_mean':float(state.mean()),'mse_worst':float(state.max()),
         **{'mse_'+name:float(state[i]) for i,name in enumerate(v4.STATES)},
         'household_p95_worst':float(np.quantile(household.max(axis=0),.95))}
    actual=float(costs[choice[selected]].sum());late=int(np.sum(qd['arrival'][choice[selected],selected]>qd['deadline'][selected]))
    # Algebraic linear-feature identity independently checked by invariant test.
    assert late==0
    return {**met,'actual_deployment_cost':actual,'purchases':len(selected),
            'fast_purchases':int(np.sum(choice==0)),'slow_purchases':int(np.sum(choice==1)),
            'late_purchases':late}


def oracle_scores(data,ch,w,trans,qd,true_ch,c,response):
    s=v5.sensitivity(data,w,trans);beta=true_response(data,trans,c,response)
    tq=[v5.conditional_query(data.observed,data.age,true_ch,source['noise_sd']**2) for source in c['acquisition']['sources']]
    fitted_dv=np.stack([q[3].ravel() for q in qd['query']]);true_dv=np.stack([q[3].ravel() for q in tq])
    return {'rank_fitted_response_fitted_channel':fitted_dv*s.ravel()[None]**2,
            'rank_true_response_fitted_channel':fitted_dv*beta.ravel()[None]**2,
            'rank_fitted_response_true_channel':true_dv*s.ravel()[None]**2,
            'rank_true_response_true_channel':true_dv*beta.ravel()[None]**2,
            'oracle_signed_true_innovation':true_dv*(2*s*beta-s*s).ravel()[None]},tq


def train_privacy(c):
    p=v5.privacy(c)
    return {'training_recipe_epsilon':p['epsilon_per_train_recipe'],'delta':p['delta'],
            'sentinel_privacy':'not privately released; target labels have no DP protection',
            'nominal_only':'secret-randomness mechanism accounting, not public-seeded synthetic artifact'}


def study_seed(seed,c):
    cfg=c['study'];out={k:[] for k in ['per_seed','oracle_per_seed','sentinel_diagnostics','sentinel_queries','cost_ledger','audits','public_calibration']}
    costs=np.array([s['cost'] for s in c['acquisition']['sources']]);pbudget=train_privacy(c)
    for ci,(condition,scenario) in enumerate(cfg['scenarios'].items()):
        for ri,(response_name,response) in enumerate(cfg['response_types'].items()):
            tag=1000000+ci*100000+ri*10000;common={'seed':seed,'condition':condition,'response_type':response_name}
            ch,trans,start,public,pubids=v5.public_model(seed,tag,scenario['source_family'],c,response['interaction'])
            train=generated(seed,tag+10,cfg['fit_households'],scenario['fit_family'],True,False,c,response)
            tx,ty=v5.transformed(train,ch,trans)
            w,fitdiag=v5.fit_dp(seed,tag+20,tx,ty,start,'full',cfg['state_weights'],c,cfg['fit_households'])
            target=generated(seed,tag+11,max(cfg['target_sentinel_households']),scenario['sentinel_family'],True,True,c,response)
            qpub=v5.query_data(seed,tag+21,public,ch,c);qtarget=v5.query_data(seed,tag+22,target,ch,c)
            public_mean,public_lower,pdiag=v5.calibrate_utility(public,ch,w,trans,qpub)
            public_cost=float((qpub['eligible']*costs[:,None]).sum())
            for d in pdiag:out['public_calibration'].append({**common,**d})
            plan_source=sentinel_plan(seed,tag+31,public,qpub,c);plan_target=sentinel_plan(seed,tag+32,target,qtarget,c)
            frozen={}
            for n in cfg['target_sentinel_households']:
                source=observe_sentinel(public,ch,w,trans,qpub,plan_source,n,cfg['public_label_cost'],c)
                sentinel=observe_sentinel(target,ch,w,trans,qtarget,plan_target,n,cfg['target_label_cost'],c)
                frozen[n]=(source,sentinel)
                for domain,stat in [('source',source),('target',sentinel)]:
                    label={**common,'sentinel_households':n,'sentinel_domain':domain}
                    out['sentinel_diagnostics'].extend([{**label,**d} for d in stat['diagnostics']])
                    out['sentinel_queries'].extend([{**label,**d} for d in stat['queries']])
                    out['cost_ledger'].append({**label,**stat['receipt'],'policy_frozen_digest':stat['digest']})
            # Test is generated only after all target/source pilot decisions freeze.
            test=generated(seed,tag+12,cfg['test_households'],scenario['test_family'],True,True,c,response)
            qtest=v5.query_data(seed,tag+23,test,ch,c);allids=pubids+train.ids+target.ids+test.ids
            assert len(allids)==len(set(allids))
            decision_cases=test.observed.size
            mtest,btest,ytest=baseline_prediction(test,ch,w,trans)
            cache=(mtest,btest,ytest,v5.sensitivity(test,w,trans))
            testdigests={n:(frozen[n][0]['digest'],frozen[n][1]['digest']) for n in frozen}
            for n,(source,sentinel) in frozen.items():
                scores=score_inputs(test,ch,w,trans,qtest,public_mean,public_lower,source,sentinel)
                for frac in cfg['budget_units_per_case']:
                    cap=int(np.floor(frac*decision_cases))
                    for price in cfg['prices_per_unit']:
                        for basis in cfg['budget_panels']:
                            names=cfg['deploy_policies'] if basis=='deployment_cap' else cfg['total_budget_policies']
                            for name in names:
                                if name.startswith('source_sentinel'):receipt=source['receipt']
                                elif name.startswith('target_sentinel'):receipt=sentinel['receipt']
                                elif name.startswith('public_'):receipt={'query_cost':public_cost,'label_cost':0.,'unique_labels':0,'queries':int(qpub['eligible'].sum()),'total_upfront_cost':public_cost}
                                else:receipt={'query_cost':0.,'label_cost':0.,'unique_labels':0,'queries':0,'total_upfront_cost':0.}
                                upfront=float(receipt['total_upfront_cost'])
                                choice=np.full(decision_cases,-1,int) if name=='none' else actions(scores[name],qtest,costs,cap,price,upfront,basis)
                                feasible=choice is not None
                                if feasible:met=evaluate(test,ch,w,trans,qtest,choice,c,cache=cache)
                                else:met={k:float('nan') for k in ['mse_mean','mse_worst','mse_normal','mse_stale','mse_missing','household_p95_worst','actual_deployment_cost','purchases','fast_purchases','slow_purchases','late_purchases']}
                                total=met['actual_deployment_cost']+upfront
                                if feasible and basis=='total_cap':assert total<=cap+1e-9
                                label={**common,'sentinel_households':n,'budget_basis':basis,'budget_per_case':frac,'price':price,'policy':name}
                                out['per_seed'].append({**label,**met,'feasible':feasible,'decision_cases':decision_cases,'common_cap':cap,
                                  'upfront_query_cost':receipt['query_cost'],'upfront_label_cost':receipt['label_cost'],
                                  'upfront_total_cost':upfront,'upfront_queries':receipt['queries'],'upfront_unique_labels':receipt['unique_labels'],
                                  'total_actual_cost':total,'deployment_objective_mse_plus_price':met['mse_mean']+price*met['actual_deployment_cost']/decision_cases,
                                  'total_objective_mse_plus_price':met['mse_mean']+price*total/decision_cases,
                                  'nominal_training_epsilon':pbudget['training_recipe_epsilon'],'training_households':len(train.ids),
                                  'target_sentinel_is_dp':False,'policy_uses_target_labels':name.startswith('target_sentinel'),
                                  'target_sentinel_condition_matches_test':scenario['sentinel_family']==scenario['test_family'],
                                  'fitted_predictor_fixed':True,'clipping_rate':fitdiag['clipping_rate']})
            assert testdigests=={n:(frozen[n][0]['digest'],frozen[n][1]['digest']) for n in frozen}
            oracle,truthqueries=oracle_scores(test,ch,w,trans,qtest,true_channel(scenario['test_family'],c),c,response)
            for frac in cfg['budget_units_per_case']:
                cap=int(np.floor(frac*decision_cases))
                for name in cfg['oracle_policies']:
                    martingale=name=='oracle_signed_true_innovation'
                    choice=v5.choose(oracle[name],costs,qtest['eligible'],cap,qtest['priority'],martingale,0.)
                    met=evaluate(test,ch,w,trans,qtest,choice,c,truthqueries if martingale else None,cache)
                    if not martingale:assert met['actual_deployment_cost']==cap
                    out['oracle_per_seed'].append({**common,'budget_per_case':frac,'policy':name,**met,'common_cap':cap,
                       'uses_oracle_information':name!='rank_fitted_response_fitted_channel',
                       'update_channel':'true_centered_innovation' if martingale else 'fitted',
                       'baseline_and_predictor_fixed':True,'optional_purchases':martingale,
                       'mean_ranking_score':float(oracle[name].mean())})
            out['audits'].append({**common,'split_ids_disjoint':True,'unique_households':len(allids),
              'train_households':len(train.ids),'sentinel_households':len(target.ids),'test_households':len(test.ids),
              'test_generated_after_policy_freeze':True,'pilot_statistics_unchanged_during_test':True,
              'source_family':scenario['source_family'],'fit_family':scenario['fit_family'],
              'sentinel_family':scenario['sentinel_family'],'test_family':scenario['test_family'],
              'null_target_weather':response['null_target_weather'],'private_alpha_selection_integrated':False,
              'full_public_query_cost':public_cost})
    return out
