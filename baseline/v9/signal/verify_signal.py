#!/usr/bin/env python3
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json,math,itertools,argparse
import numpy as np
from scipy.stats import binom
from signal_v9 import ROOT,LAB,ARMS,INDEPENDENT_CURRENT,old8,normalize,decide,prepare,fast_unsupervised,betting_upper,log_betting_capital,acquire,expected_loss,dump

def verify():
    cfg=json.loads((ROOT/'protocol.json').read_text())['sentinel'];checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    A,p0,worlds=old8.worlds(cfg,'strong_control');E,B=A.shape
    rng=np.random.default_rng(9991103);counts=np.stack([rng.multinomial(2048,A[:,y]) for y in range(B)],axis=1)
    truth=worlds['partial_law_shift'];events=rng.multinomial(2048,truth.sum(1))
    full=old8.draw_observations(truth,2048,9991104)
    fast=fast_unsupervised(counts,p0,events,cfg)
    legacy=old8.old6.unsupervised(counts,p0,events,cfg,1)
    check('fast_base_equals_legacy',np.array_equal(fast[1]['mature_baseline'],legacy[1]['mature_baseline']))
    check('fast_spectral_equals_legacy',np.array_equal(fast[1]['spectral'],legacy[1]['spectral']))
    for n in cfg['current_label_budgets']:
        outputs,decisions,pool=decide(counts,p0,events,full[:n],cfg,fast)
        oldout,olddiag,_=old8.decide(counts,p0,events,full[:n],cfg,legacy)
        check(f'legacy_forecast_exact_n{n}',np.array_equal(outputs['split_eb'],oldout['sentinel_certified_erm8']))
        check(f'legacy_selection_exact_n{n}',decisions['split_eb']['selected']==olddiag['audit']['sentinel_certified_erm8']['selected'])
        if n:
            oldbounds=olddiag['audit']['sentinel_certified_erm8']['bounds']
            check(f'legacy_bounds_exact_n{n}',all(x['upper']==y['upper'] for x,y in zip(decisions['split_eb']['bounds'],oldbounds)))
        check(f'all_event_marginals_n{n}',all(np.allclose(Q.sum(1),outputs['mature_baseline'].sum(1),atol=3e-15,rtol=0) for Q in outputs.values()))
        check(f'positive_probabilities_n{n}',all(np.all(Q>0) for Q in outputs.values()))
        for arm in ARMS:
            d=decisions[arm]
            eligible=[b for b in d['bounds'] if b['upper'] is not None and b['upper'] < -cfg['minimum_gain']]
            expected=min(eligible,key=lambda b:(b['ranking_empirical_difference'],b['candidate']))['candidate'] if eligible else 'baseline'
            check(f'common_odd_ranking_{arm}_n{n}',d['selected']==expected)
            check(f'audit_access_{arm}_n{n}',all(b['audit_labels']==(n if arm.startswith('independent') and b['candidate'] in INDEPENDENT_CURRENT else n//2) for b in d['bounds']))
    a=full[:128].copy();b=a.copy();b[1::2,1]=(b[1::2,1]+1)%B
    _,_,pa,_=prepare(counts,p0,events,a,cfg,fast);_,_,pb,_=prepare(counts,p0,events,b,cfg,fast)
    check('odd_labels_cannot_change_any_candidate',all(np.array_equal(pa[k]['joint'],pb[k]['joint']) for k in pa))
    b=a.copy();b[::2,1]=(b[::2,1]+1)%B
    _,_,pc,_=prepare(counts,p0,events,b,cfg,fast)
    check('even_labels_cannot_change_p0_or_spectral',all(np.array_equal(pa[k]['joint'],pc[k]['joint']) for k in INDEPENDENT_CURRENT))
    check('fixed_fit_candidates_really_use_even_labels',any(not np.array_equal(pa[k]['joint'],pc[k]['joint']) for k in pa if k not in INDEPENDENT_CURRENT))
    for p in [.05,.2,.5,.8,.95]:
        n=24;k=np.arange(n+1);prob=binom.pmf(k,n,p)
        wealth=np.array([math.exp(log_betting_capital(p,np.array([0.,1.]),np.array([n-int(ki),int(ki)]))) for ki in k])
        check(f'capital_mean_one_bernoulli_{p}',abs(float(prob@wealth)-1)<1e-10)
        check(f'exact_fixed_time_type1_bernoulli_{p}',float(prob[wealth>=20].sum())<=.05+1e-12)
    values=np.array([.02,.03,.05,.08,.1,.15]*20)
    means=np.linspace(0,.999,501)
    capitals=np.array([log_betting_capital(m,values,np.ones(len(values))) for m in means])
    check('capital_monotone_null_mean',np.all(np.diff(capitals)>=-1e-12))
    up=betting_upper(values,0,1,.00125)
    check('upper_in_known_support',0<=up<=1)
    check('upper_retains_bracket',log_betting_capital(up,values,np.ones(len(values)))>=math.log(800)-1e-10)
    check('constant_support_exact',betting_upper(np.full(7,.3),.3,.3,.05)==.3)
    check('empty_audit_support_bound',betting_upper([],0,1,.05)==1)
    check('endpoint_all_ones',betting_upper(np.ones(32),0,1,.05)==1)
    check('affine_rescaling',abs(betting_upper(2+3*values,2,5,.00125)-(2+3*up))<1e-12)
    requests=[]
    def provider(n):requests.append(n);return full[:n].copy()
    def decider(prefix):return decide(counts,p0,events,prefix,cfg,fast)
    last,used,now,trace=acquire(provider,decider,cfg['current_label_budgets'],512,'independent_betting',24,1024)
    check('provider_called_for_exact_trace',requests==[x['requested_labels'] for x in trace])
    check('requests_monotone_prefix',all(a<b for a,b in zip(requests,requests[1:])))
    check('no_postadoption_purchase',sum(x['adopted'] for x in trace)<=1 and (not any(x['adopted'] for x in trace[:-1])))
    check('delay_equals_requests_times_service_delay',now==24*len(trace))
    requests.clear();last,used,now,trace=acquire(provider,decider,cfg['current_label_budgets'],512,'independent_betting',1024,1024)
    check('known_deadline_avoids_useless_request',not requests and used==0 and last is None)
    # Same label-free observable law is not classified using an evaluator world name.
    ev1=old8.draw_observations(worlds['prior_shift'],2048,33445)[:,0]
    ev2=old8.draw_observations(worlds['same_events_law_shift'],2048,33445)[:,0]
    check('same_event_worlds_have_same_observations',np.array_equal(ev1,ev2))
    q1=decide(counts,p0,np.bincount(ev1,minlength=E),np.empty((0,2),int),cfg)[0]
    q2=decide(counts,p0,np.bincount(ev2,minlength=E),np.empty((0,2),int),cfg)[0]
    check('no_label_worlds_indistinguishable',all(np.array_equal(q1[k],q2[k]) for k in q1))
    return dict(passed=len(checks),checks=checks)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT/'invariant_verification.json'))
    args=p.parse_args();result=verify();dump(args.output,result);print(json.dumps(dict(passed=result['passed'])))
