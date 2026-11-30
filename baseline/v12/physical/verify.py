"""Audit information boundary, exact t contracts, accounting and replay checks."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,inspect,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import t,ttest_1samp,binomtest
import core,run
HERE=Path(__file__).resolve().parent
def precheck():
    cfg=json.loads((HERE/'protocol.json').read_text());checks={};checks['seed_collision']=run.seed_collision_check(cfg)
    reference=np.zeros(12);d=np.column_stack([np.linspace(.01,.05,12),np.linspace(.05,.02,12),np.linspace(.02,.04,12),np.linspace(.03,.07,12)])
    a=core.make_plan(reference,d,['full4','full7','prefix4','prefix7'],'block_t',np.random.default_rng(9),total=36)
    b=core.make_plan(reference,d,['full4','full7','prefix4','prefix7'],'block_t',np.random.default_rng(9),total=72)
    np.testing.assert_array_equal(a.directions,b.directions);assert a.df==2 and b.df==5
    checks['same_candidate_menu_block3_block6_only_replication_difference']=True
    obs=np.random.default_rng(10).normal(.03,.04,(12,10))
    for base in [a,b,core.make_plan(reference,d,['full4','full7','prefix4','prefix7'],'joint_t',np.random.default_rng(11),total=36,simulations=4096)]:
        for strategy in cfg['focus_strategies']:
            plan=core.focus_plan(base,strategy);np.testing.assert_array_equal(plan.counts,base.counts)
            dec=core.decide(plan,obs)
            if strategy=='singleton':
                np.testing.assert_array_equal(plan.directions,base.directions[:,[1]])
                np.testing.assert_allclose(plan.critical,t.ppf(.975,plan.df))
            else:np.testing.assert_allclose(plan.critical,t.ppf(1-.025*np.array([.1,.7,.1,.1]),plan.df))
            assert plan.numerical_alpha==0 and plan.quantile_draws==0
            if plan.method=='block_t':
                n=int(plan.counts[0]);z=(obs[:,:n]-reference[:,None]).T@(plan.weights[:,None]*plan.directions)
                np.testing.assert_allclose(dec['moment_lower'],z.mean(0)-plan.critical*z.std(0,ddof=1)/np.sqrt(n),atol=1e-14)
            changed=obs.copy()
            for i,n in enumerate(plan.counts):changed[i,n:]=1e9
            other=core.decide(plan,changed)
            for k in ['moment','standard_error','upper','candidate_lambda']:np.testing.assert_array_equal(dec[k],other[k])
    checks['focused_marginal_t_and_Bonferroni_critical_values_exact']=True
    checks['same_original_counts_and_unpurchased_observation_poison_invariance']=True
    assert set(inspect.signature(core.focus_plan).parameters)=={'plan','strategy'}
    assert not set(inspect.signature(core.decide).parameters)&{'test','truth','mechanism','evaluation'}
    checks['decision_API_excludes_hidden_truth_and_test_targets']=True
    assert core.cost(0,72,36)['n_observed_pairs']==108 and core.cost(0,72,72)['n_observed_pairs']==144
    assert core.contract_valid('block_t','gaussian_correlated') and not core.contract_valid('joint_t','gaussian_correlated')
    assert not core.contract_valid('block_t','student_t4_stress')
    checks['budgets_and_noise_contracts']=True
    result=dict(passed=True,checks=checks,n_checks=len(checks));run.write_json(HERE/'PRECHECK.json',result);print(json.dumps(result),flush=True)
def finalcheck():
    run.validate_lock();cfg=json.loads((HERE/'protocol.json').read_text());out=HERE/'results';checks={}
    rows=pd.read_csv(out/'per_seed.csv');cert=pd.read_csv(out/'certificates.csv');plans=pd.read_csv(out/'audit_plans.csv');foot=pd.read_csv(out/'policy_footprints.csv.gz')
    assert not rows.duplicated(run.GRAIN).any() and len(rows.seed.unique())==16
    assert rows.n_observed_pairs.max()==144 and rows.anchor_max_change_kwh.max()==0 and rows.constraint_min_slack.min()>=-1e-8
    assert not foot.duplicated(['seed','mechanism','cell','method','role','point_index','replication']).any()
    fc=foot.groupby(['seed','mechanism','cell','method']).size();costs=rows.drop_duplicates(['seed','mechanism','cell','method']).set_index(['seed','mechanism','cell','method']).n_observed_pairs
    pd.testing.assert_series_equal(fc.sort_index(),costs[costs>0].sort_index(),check_names=False)
    checks['all16_seed_grain_costs_physical_anchors_constraints_and_unique_purchases']=True
    for r in plans.to_dict('records'):
        n=np.array(json.loads(r['counts_json']));assert n.sum()==r['n_target_audit_pairs']
        if r['certificate_algorithm']=='block_t':assert len(set(n))==1 and r['df']==n[0]-1
        else:assert r['df']==n.sum()-len(n) and n.min()>=2
    q=plans[plans.method.isin(['target72_block3','target72_block6'])].pivot(index=['seed','mechanism','cell'],columns='method',values='candidates_sha256')
    assert (q.target72_block3==q.target72_block6).all()
    checks['block3_6_exact_same_target72_candidate_menu_predictions']=True
    assert not cert.loc[cert.event_contains_truth,'harmful_adoption'].any()
    assert not cert.loc[cert.event_contains_truth,'practical_margin_failure'].any()
    assert not cert.population_mae_certificate.any()
    checks['covered_event_menu_bound_and_no_continuous_certificate_claim']=True
    selection=json.loads((HERE/'SELECTED_PARAMETERS.json').read_text());assert not selection['final_results_seen']
    assert run.sha(HERE/'development/per_seed.csv')==selection['development_per_seed_sha256']
    for seed in cfg['test_seeds']:
        lock=json.loads((out/'model_locks'/f'seed_{seed}.json').read_text());assert not lock['audit_observations_seen'] and all(p['planned_before_audit'] for p in lock['plans'])
    checks['development_selection_and_all_models_plans_frozen_before_audit']=True
    pr=pd.read_csv(out/'primary_comparisons.csv');assert len(pr)==5
    for spec in cfg['primary_comparisons']:
        sub=rows[rows.noise_mode.isin(spec['noise_modes'])].groupby(['seed','method']).response_mae_kwh.mean().unstack()
        a=sub[spec['candidate']].to_numpy();b=sub[spec['reference']].to_numpy();d=a-b;r=pr[pr.id==spec['id']].iloc[0]
        np.testing.assert_allclose([a.mean(),b.mean(),d.mean()],[r.candidate_mean,r.reference_mean,r.difference],atol=1e-12)
        np.testing.assert_allclose(float(ttest_1samp(d,0).pvalue),r.p_t,atol=1e-12)
        nf=sum(s['family']==spec['family'] for s in cfg['primary_comparisons']);m=a-.99*b
        np.testing.assert_allclose(m.mean()+t.ppf(1-.05/nf,15)*m.std(ddof=1)/4,r.practical_simultaneous95_high,atol=1e-12)
    for _,group in pr.groupby('family'):
        for raw,adj in [('p_t','p_t_holm'),('p_sign','p_sign_holm')]:
            ids=np.argsort(group[raw].to_numpy());values=group[raw].to_numpy();expected=np.empty(len(ids));expected[ids]=np.minimum(1,np.maximum.accumulate(values[ids]*(len(ids)-np.arange(len(ids)))))
            np.testing.assert_allclose(expected,group[adj],atol=1e-12)
    checks['five_primary_seed_statistics_Holm_and_practical_margins']=True
    ca=pd.read_csv(out/'independent_calibration.csv');assert len(ca)==75 and (ca.independent_trials==20000).all()
    assert set(ca.geometry)=={'beneficial','near_zero','adversarial'} and {'selected_iid36','selected_corr72'}<=set(ca.method)
    checks['fresh_selected_method_calibration_20000_trials_all_geometries']=True
    replay=HERE/'reproduction_first';seed=cfg['test_seeds'][0]
    for fn in ['per_seed.csv','certificates.csv','candidate_bounds.csv','audit_plans.csv','menu_audit.csv','query_ledger.csv.gz','policy_footprints.csv.gz']:
        a=pd.read_csv(out/fn);b=pd.read_csv(replay/fn);pd.testing.assert_frame_equal(a[a.seed==seed].reset_index(drop=True),b.reset_index(drop=True),check_exact=True)
    for fn in ['independent_calibration.csv','calibration_trials.csv.gz','calibration_plan_lock.json',f'model_locks/seed_{seed}.json']:assert run.sha(out/fn)==run.sha(replay/fn)
    checks['one_seed_plus_new_calibration_exact_independent_replay']=True
    pivot=rows.pivot(index=['seed','mechanism','cell','noise_mode'],columns='method',values='response_mae_kwh')
    continuous_harm={name:int(((pivot[name]-pivot.frozen_base)>1e-12).sum()) for name in ['selected_iid','selected_corr']}
    checks['source_lock_preserved']=bool(run.validate_lock())
    result=dict(passed=True,checks=checks,n_checks=len(checks),performance_rows=len(rows),certificate_rows=len(cert),continuous_MAE_harm_vs_frozen_count=continuous_harm,
        fixed_menu_harm=int(cert.harmful_adoption.sum()),scope='one-seed replay and all fresh calibration; conditional fixed-menu guarantee, no population MAE certificate')
    run.write_json(HERE/'VERIFICATION.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pre','final'],required=True);a=p.parse_args();precheck() if a.phase=='pre' else finalcheck()
