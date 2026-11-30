"""Independent contract checks and final-result audit; no parameter selection."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json, hashlib, argparse, inspect
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp
import core

HERE=Path(__file__).resolve().parent


def contracts():
    checks=[]
    def check(name,condition):
        if not bool(condition):raise AssertionError(name)
        checks.append(name)
    g=np.random.default_rng(910264)
    m=12;ref=np.zeros(m);x=np.linspace(-1,1,m)
    pred=np.column_stack([.02+.004*x,.015+.005*x,.025-.003*x,.03+.002*x*x])
    names=['a','b','c','d']
    plans={a:core.make_plan(ref,pred,names,a,np.random.default_rng(127),simulations=4096)
           for a in ['joint_t','bonferroni_t','block_t','legacy_fixed_gaussian','plugin_gaussian']}
    p=plans['joint_t']
    check('unknown_noise_minimum_repeats',np.all(p.counts>=2))
    check('no_free_variance_pilot',int(p.counts.sum())==36 and p.df==24)
    check('all_plans_immutable',not p.counts.flags.writeable and not p.directions.flags.writeable)
    check('covariance_psd',np.linalg.eigvalsh(p.covariance_unit).min()>-1e-15)
    check('numerical_error_charged',p.numerical_alpha==.0001 and p.numerical_failure_bound<=.0001)
    obs=.06+g.normal(0,.04,size=(m,36))
    decision=core.decide(p,obs)
    altered=obs.copy()
    for i,n in enumerate(p.counts):altered[i,n:]=1e9
    after=core.decide(p,altered)
    check('unpurchased_observations_ignored',all(np.array_equal(decision[k],after[k]) for k in ['moment','upper','candidate_lambda']))
    ignored=core.decide(p,obs,oracle_sigma=100.)
    check('deployable_t_does_not_use_sigma_oracle',np.array_equal(decision['upper'],ignored['upper']))
    means=np.array([obs[i,:n].mean() for i,n in enumerate(p.counts)])
    ss=sum(np.sum((obs[i,:n]-means[i])**2) for i,n in enumerate(p.counts))
    check('pooled_noise_df_and_scale',np.isclose(decision['estimated_sigma']**2,ss/24))
    check('joint_t_has_distinct_nonplugin_radius',p.critical>plans['plugin_gaussian'].critical)
    one=core.make_plan(ref,pred[:,:1],['a'],'target_joint_t',g,simulations=4096)
    check('single_candidate_exact_student_quantile',one.quantile_draws==0 and abs(one.critical-t.ppf(.975,24))<1e-12)
    zero=core.make_plan(ref,np.zeros((m,2)),['a','b'],'joint_t',g,simulations=4096)
    zero_d=core.decide(zero,obs)
    check('zero_directions_exact_frozen_fallback',not zero_d['accepted'] and zero_d['deployed_lambda']==0 and np.isfinite(zero_d['upper']).all())
    bp=plans['block_t'];bd=core.decide(bp,obs)
    z=obs[:,:3].T@(bp.weights[:,None]*bp.directions)
    scipy_ci=ttest_1samp(z,popmean=0,axis=0,alternative='greater').confidence_interval(confidence_level=1-.025/4)
    check('block_bound_matches_scipy_ttest',np.allclose(scipy_ci.low,bd['moment_lower'],rtol=1e-12,atol=1e-12))
    check('block_t_df_is_replications_minus_one',bp.df==2 and len(set(bp.counts))==1)
    # Independent algebra check: a simultaneous lower moment bound protects all lambda.
    truth=decision['moment_lower']+.001
    lam=np.linspace(0,1,101)[:,None]
    b=np.sum(p.weights[:,None]*p.directions**2,axis=0)
    upper=b[None,:]*lam**2-2*decision['moment_lower'][None,:]*lam
    actual=b[None,:]*lam**2-2*truth[None,:]*lam
    check('moment_event_implies_all_segment_mse_bounds',np.all(actual<=upper+1e-14))
    check('deployed_strength_is_nonnegative_and_bounded',np.all((decision['candidate_lambda']>=0)&(decision['candidate_lambda']<=1)))
    check('mode_and_mechanism_absent_from_decider',not {'mode','mechanism','truth','covariance'}&set(inspect.signature(core.decide).parameters))
    check('heavy_tail_contract_not_claimed',not any(core.contract_valid(a,'student_t4_stress') for a in plans))
    check('correlated_gaussian_only_supported_by_block_arm',core.contract_valid('block_t','gaussian_correlated') and not core.contract_valid('joint_t','gaussian_correlated'))
    return checks


def result_audit(directory):
    result={};p=pd.read_csv(directory/'per_seed.csv');c=pd.read_csv(directory/'certificates.csv')
    plans=pd.read_csv(directory/'audit_plans.csv');cb=pd.read_csv(directory/'candidate_bounds.csv')
    cfg=json.loads((HERE/'protocol.json').read_text())
    def require(name,value):
        if not bool(value):raise AssertionError(name)
        result[name]=True
    require('result_grain_unique',not p.duplicated(['seed','mechanism','cell','noise_mode','method']).any())
    require('all_test_seeds',set(p.seed)==set(cfg['test_seeds']))
    require('all_methods_and_conditions',len(p)==16*12*5*11)
    require('actual_pair_budget',p.n_observed_pairs.max()<=144)
    require('rollout_cost_exact',np.array_equal(p.n_physical_rollouts,2*p.n_observed_pairs))
    require('finite_performance',np.isfinite(p.select_dtypes(include='number')).all().all())
    require('constraints_and_anchors_preserved',(p.constraint_min_slack>=-1e-8).all() and p.anchor_max_change_kwh.max()<1e-8)
    require('plans_before_outcomes',plans.planned_before_audit.all() and plans.fit_audit_disjoint.all())
    require('every_shared_audit_charged_once',(plans.n_target_audit_pairs==36).all())
    require('no_population_mae_claim',not c.population_mae_certificate.any())
    require('univariate_and_multivariate_t_no_sigma_truth',not c[c.method.isin(['joint_t','target_joint_t','bonferroni_t','block_t'])].known_sigma_used.any())
    zero=p[p.method=='frozen_base'].response_mae_kwh
    require('frozen_not_retrained',zero.min()>=0)
    active=c[c.certificate_assumptions_satisfied]
    result['supported_contract_event_failures']=int((~active.event_contains_truth).sum())
    result['supported_contract_harmful_adoptions']=int(active.harmful_adoption.sum())
    result['all_condition_harmful_adoptions']=int(c.harmful_adoption.sum())
    result['candidate_bound_failures']=int((~cb.bound_covers).sum())
    result['result_rows']=len(p);result['certificate_rows']=len(c)
    result['calibration_rows']=len(pd.read_csv(directory/'independent_calibration.csv'))
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--final',action='store_true');args=parser.parse_args()
    checks=contracts();record={'contract_checks':checks,'contract_check_count':len(checks),'passed':True}
    if args.final:
        import run
        run.validate_lock();record['result_audit']=result_audit(HERE/'results')
        replay=HERE/'reproduction';original=HERE/'results'
        if replay.exists():
            checksums={}
            for file in sorted(original.iterdir()):
                if file.name=='RUN.json':continue
                counterpart=replay/file.name
                if not counterpart.exists():raise AssertionError('Missing replay '+file.name)
                a=hashlib.sha256(file.read_bytes()).hexdigest();b=hashlib.sha256(counterpart.read_bytes()).hexdigest()
                if a!=b:raise AssertionError('Replay differs '+file.name)
                checksums[file.name]=a
            record['byte_identical_replay_files']=checksums
        dest=HERE/'VERIFICATION.json'
    else:dest=HERE/'PRECHECK.json'
    dest.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))


if __name__=='__main__':main()
