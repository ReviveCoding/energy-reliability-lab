"""Contract checks and independent-process replay checks, not extra seed units."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse, inspect, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp,t
import core,run

HERE=Path(__file__).resolve().parent


def precheck():
    cfg=json.loads((HERE/'protocol.json').read_text());checks={}
    checks['old_seed_collision_scan']=run.seed_collision_check(cfg)
    source=core.ref.make_bank(np.random.default_rng(991),72)
    target=core.ref.make_bank(np.random.default_rng(992),36)
    sy=core.legacy.residual_response(source,1.0)+np.random.default_rng(993).normal(0,.04,72)
    ty=core.legacy.residual_response(target,1.0)+np.random.default_rng(994).normal(0,.04,36)
    fit=core.fit_models(target,ty,.04,cfg['gray_box'])
    zero=core.fit_source_prior(source,sy,target,ty,.04,cfg['gray_box'],0.)
    for kind in fit:np.testing.assert_array_equal(fit[kind].coefficients,zero[kind].coefficients)
    checks['zero_prior_exact_frozen_target_learner']=True
    positive=core.fit_source_prior(source,sy,target,ty,.04,cfg['gray_box'],.2)
    for m in positive.values():
        assert m.constrained and m.min_slack>=-1e-8
        sa,ta,ua,_,ns=core.ref.anchor_system()
        assert float(abs(core.v5.correction(m,sa,ta,ua,ns)).max())==0
    checks['source_prior_anchors_and_gray_constraints']=True
    pri_api=set(inspect.signature(core.fit_source_prior).parameters)
    assert not pri_api.intersection({'mechanism','truth','audit','audit_outcomes','degraded','test'})
    checks['prior_learner_no_oracle_or_audit_arguments']=True
    reference=np.zeros(12);directions=np.column_stack([np.linspace(.01,.05,12),np.linspace(.05,.02,12)])
    p=core.make_plan(reference,directions,['a','b'],'block_t',np.random.default_rng(9),total=72)
    assert p.df==5 and np.all(p.counts==6)
    obs=np.random.default_rng(10).normal(.03,.04,(12,8))
    dec=core.decide(p,obs)
    contrasts=(obs[:,:6]-reference[:,None]).T@(p.weights[:,None]*p.directions)
    expected=contrasts.mean(axis=0)-t.ppf(1-.025/2,5)*contrasts.std(axis=0,ddof=1)/np.sqrt(6)
    np.testing.assert_allclose(dec['moment_lower'],expected,atol=1e-14)
    scipy_test=ttest_1samp(contrasts,0.,axis=0,alternative='greater')
    np.testing.assert_allclose(scipy_test.statistic,dec['moment']/dec['standard_error'])
    checks['block_six_vectors_df5_matches_scipy']=True
    altered=obs.copy();altered[:,6:]=1e9
    other=core.decide(p,altered)
    for k in ['moment','standard_error','upper','candidate_lambda']:np.testing.assert_array_equal(dec[k],other[k])
    checks['unpurchased_audit_observations_ignored']=True
    joint=core.make_plan(reference,directions,['a','b'],'joint_t',np.random.default_rng(11),total=36,simulations=4096)
    bonf=core.make_plan(reference,directions,['a','b'],'bonferroni_t',np.random.default_rng(11),total=36)
    np.testing.assert_array_equal(joint.counts,bonf.counts)
    assert joint.df==24 and joint.counts.min()>=2 and joint.counts.sum()==36
    assert joint.numerical_failure_bound<=.0001 and joint.numerical_alpha==.0001
    checks['retained_joint_t_repeat_and_numerical_budget']=True
    d=np.array([.04,.08,.02]);w=np.ones(3)/3;r=np.zeros(3);mu=np.array([.07,.09,.03])
    b=float(w@(d*d));g=float((w*d)@(mu-r));lower=g-.001
    for lam in np.linspace(0,1,101):
        delta=float(w@(r+lam*d-mu)**2-w@(r-mu)**2)
        upper=b*lam**2-2*lower*lam
        assert delta<=upper+1e-14
    checks['all_lambda_menu_mse_bound_algebra']=True
    assert core.cost(0,108,36)['n_observed_pairs']==144
    assert core.cost(0,72,72)['n_physical_rollouts']==288
    assert core.cost(72,36,36)['n_observed_pairs']==144
    checks['three_primary_budget_policies_exactly_144_pairs']=True
    assert core.contract_valid('block_t','gaussian_correlated')
    assert not core.contract_valid('joint_t','gaussian_correlated')
    assert not core.contract_valid('block_t','student_t4_stress')
    checks['noise_contract_scope_preserved']=True
    result=dict(status='passed',n_checks=len(checks),checks=checks,cpu_only=True,threads=1)
    run.write_json(HERE/'PRECHECK.json',result)
    print(json.dumps(result),flush=True)


def finalcheck():
    run.validate_lock();cfg=json.loads((HERE/'protocol.json').read_text())
    out=HERE/'results';rows=pd.read_csv(out/'per_seed.csv');cert=pd.read_csv(out/'certificates.csv')
    plans=pd.read_csv(out/'audit_plans.csv');foot=pd.read_csv(out/'policy_footprints.csv.gz')
    checks={}
    assert not rows.duplicated(run.GRAIN).any() and sorted(rows.seed.unique())==sorted(cfg['test_seeds'])
    checks['unique_grain_and_all_16_final_seeds']=True
    assert rows.n_observed_pairs.max()==144 and rows.anchor_max_change_kwh.max()==0
    assert rows.constraint_min_slack.min()>=-1e-8 and rows.constrained.all()
    checks['budget_anchor_and_constraint_invariants']=True
    if foot.duplicated(['seed','mechanism','cell','method','role','point_index','replication']).any():
        raise AssertionError('Repeated paid observation within a policy')
    fc=foot.groupby(['seed','mechanism','cell','method']).size()
    costs=rows.drop_duplicates(['seed','mechanism','cell','method']).set_index(['seed','mechanism','cell','method']).n_observed_pairs
    pd.testing.assert_series_equal(fc.sort_index(),costs[costs>0].sort_index(),check_names=False)
    checks['policy_footprint_counts_match_all_costs']=True
    for rec in plans.to_dict('records'):
        counts=np.asarray(json.loads(rec['counts_json']))
        assert counts.sum()==rec['n_target_audit_pairs']
        if rec['method']=='target72_block6':assert rec['df']==5 and np.all(counts==6)
        elif rec['certificate_algorithm']=='block_t':assert rec['df']==2 and np.all(counts==3)
        else:assert rec['df']==24 and counts.min()>=2
    checks['all_final_audit_count_df_contracts']=True
    assert not cert.loc[cert.event_contains_truth,'harmful_adoption'].any()
    assert not cert.loc[cert.event_contains_truth,'practical_margin_failure'].any()
    checks['covered_event_implies_safe_menu_selection']=True
    assert not cert.population_mae_certificate.any()
    checks['no_population_mae_certificate_claim']=True
    for seed in cfg['test_seeds']:
        x=json.loads((out/'model_locks'/f'seed_{seed}.json').read_text())
        assert not x['audit_observations_seen']
        assert x['plans'] and all(p['planned_before_audit'] for p in x['plans'])
    checks['every_model_and_plan_locked_before_audit']=True
    selection=json.loads((HERE/'SELECTED_PARAMETERS.json').read_text())
    assert not selection['final_results_seen'] and selection['selected_positive_strength'] in cfg['prior_strength_grid']
    assert not set(selection['development_seeds'])&set(cfg['test_seeds'])
    assert run.sha(HERE/'development/per_seed.csv')==selection['development_per_seed_sha256']
    checks['selection_is_locked_development_only']=True
    primary=pd.read_csv(out/'primary_comparisons.csv')
    assert len(primary)==5 and (primary.n_pairs==16).all()
    checks['primary_unit_is_seed_not_raw_rows']=True
    calibration=pd.read_csv(out/'independent_calibration.csv')
    assert set(calibration.geometry)==set(cfg['calibration_geometries'])
    assert (calibration.independent_trials==cfg['calibration_trials']).all()
    checks['harmful_and_zero_geometry_calibration_present']=True
    replay=HERE/'reproduction_first'
    replay_info={}
    if replay.exists() and (replay/'RUN.json').exists():
        seed=cfg['test_seeds'][0]
        for name in ['per_seed.csv','certificates.csv','candidate_bounds.csv','audit_plans.csv','menu_audit.csv',
                     'query_ledger.csv.gz','policy_footprints.csv.gz']:
            a=pd.read_csv(out/name);b=pd.read_csv(replay/name)
            pd.testing.assert_frame_equal(a[a.seed==seed].reset_index(drop=True),b.reset_index(drop=True),check_exact=True)
            replay_info[name]=True
        for name in ['independent_calibration.csv','calibration_trials.csv.gz','calibration_plan_lock.json',f'model_locks/seed_{seed}.json']:
            assert run.sha(out/name)==run.sha(replay/name);replay_info[name]=True
        checks['first_seed_and_all_calibration_independent_process_replay']=True
    else:raise AssertionError('Independent replay must complete first')
    valid=cert[cert.certificate_assumptions_satisfied]
    result=dict(status='passed',checks=checks,n_checks=len(checks),n_raw_performance_rows=len(rows),
        n_certificate_rows=len(cert),n_final_seeds=16,n_primary_comparisons=5,
        supported_contract_rows=len(valid),supported_event_failures=int((~valid.event_contains_truth).sum()),
        supported_harmful_adoptions=int(valid.harmful_adoption.sum()),
        replay_scope='First final performance seed plus all fixed-geometry calibration trials; not all16 performance seeds',
        replay_checks=replay_info,locked_source_and_dependencies_unchanged=True,
        max_anchor_change=float(rows.anchor_max_change_kwh.max()),minimum_constraint_slack=float(rows.constraint_min_slack.min()),
        result_hashes={str(p.relative_to(out)):run.sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
    run.write_json(HERE/'VERIFICATION.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='result_hashes'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pre','final'],required=True)
    args=p.parse_args();precheck() if args.phase=='pre' else finalcheck()
