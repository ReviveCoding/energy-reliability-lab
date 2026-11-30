#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import inspect,copy,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
from signal_v11 import *

def precheck():
    protocol=load_json(ROOT/'protocol.json');checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    for fun in (run_action_policy,action_values,run_legacy_policy):
        params=set(inspect.signature(fun).parameters)
        check(fun.__name__+'_no_privileged_arguments',not params&{'truth','world','scenario','risk','future','case'})
    groups=[set(protocol[k]) for k in ('development_seeds','selection_seeds','test_seeds')]
    check('seed_disjoint',all(not groups[i]&groups[j] for i in range(3) for j in range(i)))
    check('same_five_planned_certificate_looks',protocol['sentinel']['current_label_budgets']==[0,32,128,512,2048])
    generation=copy.deepcopy(protocol);generation['budgets']=protocol['active_budgets']
    cases=[];fixed_cache={}
    for op,sc,truth,current,law,p0,counts,unsup in v10.make_episodes(protocol['debug_seed'],generation):
        if sc!='same_events_law_shift':continue
        case,aa=v10.build_case(protocol['debug_seed'],-1,op,sc,truth,current,law,p0,counts,unsup,generation)
        cases.append(case)
        for row in aa:
            check(f'{op}_{row["budget"]}_{row["candidate"]}_scope',row['audit_labels']==(row['budget'] if row['candidate'] in FIXED else row['budget']//2))
            check(f'{op}_{row["budget"]}_{row["candidate"]}_delta',abs(row['per_candidate_delta']-.05/40)<1e-15)
        altered=current.copy();altered[32:]=altered[32:][::-1]
        a=v10.decide(law,p0,counts,current[:32],protocol['sentinel'],unsup)
        b=v10.decide(law,p0,counts,altered[:32],protocol['sentinel'],unsup)
        check(op+'_future_labels_do_not_change_prefix',a[1]==b[1])
        for n in protocol['active_budgets']:
            obs=observable_state(case['states'][str(n)],n)
            check(f'{op}_{n}_provider_scrubs_truth',set(obs)=={'n','features','selected','adopted','forecast_sha256'})
    old=load_json(LAB/'v10/signal/development/selected_models.json')
    for ci,case in enumerate(cases):
      for delay in protocol['delays']:
        paths=[]
        for early in (False,True):
            provider=PrefixProvider(case['states'],protocol['active_budgets'])
            path=run_legacy_policy(provider,old,protocol,delay,'legacy',early);path['delay']=delay;paths.append(path)
            check(f'{ci}_{delay}_{early}_full_service_partition',sum(s['end']-s['start'] for s in path['segments'])==protocol['horizon'])
            check(f'{ci}_{delay}_{early}_all_purchases_requested',provider.requests[-1]==path['labels'])
        check(f'{ci}_{delay}_early_purchase_path_identical',[x['requested_labels'] for x in paths[0]['trace']]==[x['requested_labels'] for x in paths[1]['trace']])
        if delay==0:check(f'{ci}_zero_delay_ablation_exact',evaluate_path(case,paths[0],protocol)==evaluate_path(case,paths[1],protocol))
    # Target identity and the fixed-candidate zero target use real generated
    # candidates. Training on debug cases here is only an API/invariant test.
    model,targets=train_action_model(cases,protocol,penalty=10.)
    check('telescoping_targets',all(abs(r['information_target']+r['learning_target']-r['total_target'])<1e-12 for r in targets))
    check('fixed_learning_zero',all(abs(r['learning_target'])<1e-12 for r in targets if r['rollout_candidate'] in FIXED or r['rollout_candidate']=='baseline'))
    for ci,case in enumerate(cases):
        changed=copy.deepcopy(case)
        changed['baseline_risk']=999.
        for state in changed['states'].values():
            state['risk']=-500.;state['candidate_risks']={k:777. for k in state['candidate_risks']}
        original=run_action_policy(PrefixProvider(case['states'],protocol['active_budgets']),model,protocol,24,True)
        tampered=run_action_policy(PrefixProvider(changed['states'],protocol['active_budgets']),model,protocol,24,True)
        check(f'{ci}_truth_perturbation_invariant',original==tampered)
        check(f'{ci}_snapshot_arrival_before_service',all(seg['snapshot_budget'] in [x['requested_labels'] for x in original['trace'] if x['elapsed']<=seg['start']] for seg in original['segments']))
    dump(ROOT/'PRECHECK.json',dict(passed=len(checks),checks=checks,debug_seed=protocol['debug_seed'],test_data_used=False))
    print('Prechecks passed',len(checks),flush=True)

def finalcheck():
    p=load_json(ROOT/'protocol.json');checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    d=pd.read_csv(ROOT/'results/policy_rows.csv');a=pd.read_csv(ROOT/'results/evaluation_audit_rows.csv')
    check('7200_policy_rows',len(d)==16*10*3*15)
    check('16_new_seeds',set(d.seed)==set(p['test_seeds']))
    check('unique_policy_keys',not d.duplicated(['seed','operator','scenario','label_delay','method']).any())
    check('all_labels_paid',np.allclose(d.objective,d.episode_average_log_loss+p['price']*d.current_label_requests/p['horizon'],rtol=0,atol=1e-12))
    check('abstentions_charged',np.array_equal(d.paid_but_abstained_labels,np.where(d.adopted,0,d.current_label_requests)))
    check('fixed_one_batch',(d[d.method.isin(['fixed_certified','fixed_supervised'])].response_batches==1).all())
    check('noquery_free',(d[d.method=='no_query'].current_label_requests==0).all())
    check('no_truth_future_live',not d.true_risk_live_input.any() and not d.future_labels_for_decision.any())
    check('not_totalcost_certificate',not d.total_cost_certificate.any())
    check('audit_scopes',np.array_equal(a.audit_labels,np.where(a.candidate.isin(FIXED),a.budget,a.budget//2)))
    check('audit_delta_original_five',np.allclose(a.per_candidate_delta,.05/40,rtol=0,atol=1e-15))
    cases=load_json(ROOT/'results/evaluation_cases.json.gz');traces=load_json(ROOT/'results/policy_traces.json.gz')
    case_by={(c['seed'],c['operator'],c['scenario']):c for c in cases}
    all_snapshots_safe=True
    for tr in traces:
        case=case_by[(tr['seed'],tr['operator'],tr['scenario'])]
        for seg in tr['segments']:
            eligible=[x for x in tr['trace'] if x['elapsed']<=seg['start'] and x['requested_labels']==seg['snapshot_budget']]
            all_snapshots_safe &= bool(eligible)
            state=case['states'][str(seg['snapshot_budget'])]
            all_snapshots_safe &= state['selected']=='baseline' or state['adopted']
    check('all_service_versions_certified_after_arrival',all_snapshots_safe)
    e=d[d.method=='early_only'].set_index(['seed','operator','scenario','label_delay'])
    f=d[d.method=='frozen_v10'].set_index(['seed','operator','scenario','label_delay'])
    check('early_only_exact_same_purchases',np.array_equal(e.current_label_requests,f.current_label_requests))
    check('early_only_exact_same_batches',np.array_equal(e.response_batches,f.response_batches))
    check('early_only_delay0_exact',np.allclose(e.xs(0,level='label_delay').objective,f.xs(0,level='label_delay').objective,rtol=0,atol=1e-14))
    primary=pd.read_csv(ROOT/'results/primary_comparisons.csv')
    z=d[d.label_delay==0].groupby(['seed','method']).objective.mean().unstack()
    raw=[]
    for row in primary.itertuples():
        delta=z.v11_combined-z[row.reference];raw.append(stats.ttest_1samp(delta,0).pvalue)
        check('primary_difference_'+row.reference,abs(delta.mean()-row.difference)<1e-12)
        check('primary_n_'+row.reference,row.n_pairs==16)
        check('primary_practical_'+row.reference,bool(row.practical_mean_improvement)==bool(delta.mean()<=-.01))
    order=np.argsort(raw);adj=np.zeros(len(raw));running=0.
    for i,k in enumerate(order):running=max(running,(len(raw)-i)*raw[k]);adj[k]=min(1.,running)
    check('independent_Holm_recalculation',np.allclose(adj,primary.p_holm,atol=1e-13,rtol=1e-10))
    reused=load_json(LAB/p['reuse_training_file']);fresh=load_json(ROOT/'development/fresh_training_cases.json.gz')
    chosen=load_json(ROOT/'development/selection.json');locked=load_json(ROOT/'development/selected_model.json')
    replay,_=train_action_model(reused+fresh,p,'rich','split',chosen['penalty'],chosen['regret_weight'])
    check('selected_model_retraining_exact',replay==locked)
    refit,_=v10.train(reused+fresh,p,kind='refit_v9',penalty=10.)
    check('refit_v9_retraining_exact',refit==load_json(ROOT/'development/refit_v9_models.json'))
    rep=pd.read_csv(ROOT/'reproduction/policy_rows.csv');original=d[d.seed==p['test_seeds'][0]].reset_index(drop=True)
    numeric=[c for c in rep if pd.api.types.is_numeric_dtype(rep[c])]
    check('first_seed_actual_regeneration_numeric',all(np.allclose(rep[c],original[c],rtol=0,atol=1e-12,equal_nan=True) for c in numeric))
    other=[c for c in rep if c not in numeric]
    check('first_seed_actual_regeneration_metadata',rep[other].fillna('').equals(original[other].fillna('')))
    replica=load_json(ROOT/'reproduction/evaluation_cases.json.gz')
    check('first_seed_generated_cases_identical',replica==[c for c in cases if c['seed']==p['test_seeds'][0]])
    rr=load_json(ROOT/'reproduction/policy_traces.json.gz')
    check('first_seed_policy_traces_identical',rr==[t for t in traces if t['seed']==p['test_seeds'][0]])
    from run_v11 import check_source
    check_source();check('source_and_inherited_hashes',True)
    lock=load_json(ROOT/'policy_lock.json')
    check('locked_before_final',lock['frozen_utc']<load_json(ROOT/'results/RUN_START.json')['utc'])
    dump(ROOT/'VERIFICATION.json',dict(passed=len(checks),checks=checks,utc=utc(),
        final_seeds_generated=16,final_cases_generated=160,policy_rows=len(d),audit_rows=len(a),
        nonempty_bounds=int(a.upper.notna().sum()),observed_bound_failures=int((~a.covers).sum()),
        observed_final_risk_harm_rows=int(d.risk_harm_vs_baseline.sum()),observed_service_harm_segments=int(d.service_harm_segments.sum()),
        actual_independent_regeneration_seeds=[p['test_seeds'][0]],
        replay_scope='one complete new-seed observation/audit generation and all policy outputs; selected/refit models retrained from stored development paths',
        external_validation=False))
    print('Final checks passed',len(checks),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='final':finalcheck()
    else:precheck()
