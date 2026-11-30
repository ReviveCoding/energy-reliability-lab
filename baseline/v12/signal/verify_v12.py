#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import inspect,copy,traceback
import numpy as np,pandas as pd
from scipy import stats
from signal_v12 import *

def checker():
    checks=[]
    def check(name,condition):
        if not bool(condition):raise AssertionError(name)
        checks.append(name)
    return checks,check

def precheck():
    p=load_json(ROOT/'protocol.json');checks,check=checker()
    for fun in (run_controller,run_plan,decide_plan,_public_anchor):
        forbidden={'case','risk','truth','scenario','world','future'}
        check(fun.__name__+'_no_privileged_argument',not set(inspect.signature(fun).parameters)&forbidden)
    check('original_8_nonbaseline_candidates',len(v10.CANDIDATES)-1==8)
    check('original_five_looks',p['sentinel']['current_label_budgets']==[0,32,128,512,2048])
    groups=[set(p[k]) for k in ('calibration_seeds','selection_seeds','test_seeds')]
    check('new_splits_disjoint',all(not groups[i]&groups[j] for i in range(3) for j in range(i)))
    sources=[load_json(LAB/name) for name in p['reused_training_files']]
    inner,outer=partition_reused(sources)
    check('honest_fit_seeds48each',len({x['seed'] for x in inner})==48 and len({x['seed'] for x in outer})==48)
    check('inner_outer_fit_disjoint',not {x['seed'] for x in inner}&{x['seed'] for x in outer})
    old_seeds=set();paths=[]
    for path in sorted(LAB.glob('v*/**/protocol.json')):
        if path.is_relative_to(LAB/'v12'):continue
        obj=load_json(path);paths.append(str(path.relative_to(LAB)))
        def walk(x,key=''):
            if isinstance(x,dict):
                for k,v in x.items():walk(v,k)
            elif isinstance(x,list):
                if 'seed' in key:
                    old_seeds.update(int(a) for a in x if isinstance(a,(int,float)))
                else:
                    for a in x:walk(a,key)
            elif 'seed' in key and isinstance(x,(int,float)):old_seeds.add(int(x))
        walk(obj)
    old_seeds.update(c['seed'] for src in sources for c in src)
    check('new_seeds_no_old_protocol_collision',not set.union(*groups)&old_seeds)
    dump(ROOT/'SEED_COLLISION_CHECK.json',dict(scanned_protocols=paths,old_seed_count=len(old_seeds),
        new_seed_count=len(set.union(*groups)),collision=[],debug_seed=p['debug_seed']))
    generation=copy.deepcopy(p);generation['budgets']=p['active_budgets'];cases=[]
    from signal_v9 import prepare
    for op,sc,truth,current,law,p0,counts,unsup in v10.make_episodes(p['debug_seed'],generation):
        if sc!='same_events_law_shift':continue
        case,a=v10.build_case(p['debug_seed'],-1,op,sc,truth,current,law,p0,counts,unsup,generation);cases.append(case)
        check(op+'_all_audit_scopes',all(x['audit_labels']==(x['budget'] if x['candidate'] in v11.FIXED else x['budget']//2) for x in a))
        check(op+'_original_alpha_allocation',all(abs(x['per_candidate_delta']-.05/40)<1e-15 for x in a))
        orig=current[:128].copy();alt=orig.copy();alt[1::2,1]=(alt[1::2,1]+1)%4
        _,_,pool,_=prepare(law,p0,counts,orig,p['sentinel'],unsup)
        _,_,audit_changed,_=prepare(law,p0,counts,alt,p['sentinel'],unsup)
        check(op+'_audit_targets_cannot_fit_candidates',all(np.array_equal(pool[k]['joint'],audit_changed[k]['joint']) for k in pool))
        alt=orig.copy();alt[::2,1]=(alt[::2,1]+1)%4
        _,_,fit_changed,_=prepare(law,p0,counts,alt,p['sentinel'],unsup)
        check(op+'_fixed_candidates_independent_of_fit',all(np.array_equal(pool[k]['joint'],fit_changed[k]['joint']) for k in v11.FIXED))
        check(op+'_fitted_candidates_really_fit',any(not np.array_equal(pool[k]['joint'],fit_changed[k]['joint']) for k in pool if k not in v11.FIXED))
        for n in p['active_budgets']:
            obs=observable_state(case['states'][str(n)],n)
            check(f'{op}_{n}_observable_whitelist',set(obs)=={'n','features','selected','adopted','forecast_sha256'})
    frozen=load_json(LAB/'v10/signal/development/selected_models.json')
    dummy={};selected={}
    for delay in p['delays']:
        inside={}
        for name in INNER:
            m,_=fit_head(cases,32,'forced32_'+name,'forced32_anchor',frozen,p,delay);inside[name]=m
        outside={}
        for name in OUTER:
            m,_=fit_head(cases,0,name,'anchor',frozen,p,delay,inside,0.);outside[name]=m
        dummy[str(delay)]={'0':dict(inner=inside,outer=outside)}
        selected[str(delay)]=dict(kappa=0.,enabled=True)
    for ci,case in enumerate(cases):
      for delay in p['delays']:
        paths={}
        for plan in ('anchor','stop','jump128','jump512','forced32_anchor','forced32_stop','forced32_jump128','forced32_jump512','probe32'):
            provider=PrefixProvider(case['states'],p['active_budgets'])
            path=run_plan(provider,plan,frozen,p,delay,dummy[str(delay)]['0']['inner'])
            paths[plan]=path
            check(f'{ci}_{delay}_{plan}_ledger',provider.requests==[x['requested_labels'] for x in path['trace']] and path['labels']==provider.requests[-1])
            check(f'{ci}_{delay}_{plan}_service_partition',sum(s['end']-s['start'] for s in path['segments'])==p['horizon'] and path['segments'][0]['start']==0)
            available=True
            for seg in path['segments']:
                matches=[x for x in path['trace'] if x['requested_labels']==seg['snapshot_budget'] and x['elapsed']<=seg['start']]
                available &= bool(matches)
            check(f'{ci}_{delay}_{plan}_mature_snapshot_only',available)
        original=v11.run_legacy_policy(PrefixProvider(case['states'],p['active_budgets']),frozen,p,delay,'legacy',True)
        original['delay']=delay
        check(f'{ci}_{delay}_anchor_matches_frozen_early',evaluate_path(case,original,p)==evaluate_path(case,paths['anchor'],p))
        x=run_controller(PrefixProvider(case['states'],p['active_budgets']),dummy,selected,frozen,p,delay)
        changed=copy.deepcopy(case);changed['baseline_risk']=-999.
        for state in changed['states'].values():
            state['risk']=999.;state['supervised_risk']=-999.;state['candidate_risks']={k:999. for k in state['candidate_risks']}
        y=run_controller(PrefixProvider(changed['states'],p['active_budgets']),dummy,selected,frozen,p,delay)
        check(f'{ci}_{delay}_latent_truth_perturbation_invariance',x==y)
        noearly=no_early_service(x)
        check(f'{ci}_{delay}_early_same_purchase_trace',x['trace']==noearly['trace'] and x['labels']==noearly['labels'])
        if delay==0:check(f'{ci}_early_zero_delay_exact',evaluate_path(case,x,p)==evaluate_path(case,noearly,p))
        # The complete-target ledger must charge every batch, including probe.
        jump=paths['forced32_jump512'];ev=evaluate_path(case,jump,p)
        manual=(delay*case['states']['0']['risk']+delay*case['states']['32']['risk']+(p['horizon']-2*delay)*case['states']['512']['risk'])/p['horizon']+.1*512/p['horizon']
        check(f'{ci}_{delay}_two_batch_target_manual',abs(ev['objective']-manual)<1e-12)
    dump(ROOT/'PRECHECK.json',dict(passed=len(checks),checks=checks,debug_seed=p['debug_seed'],test_data_used=False,
        dummy_models_for_invariant_tests_only=True))
    print('Prechecks passed '+str(len(checks)),flush=True)

def _public_anchor(provider,observed,frozen,p,delay):
    return run_plan(provider,'anchor',frozen,p,delay,initial=observed)

def finalcheck():
    p=load_json(ROOT/'protocol.json');checks,check=checker()
    d=pd.read_csv(ROOT/'results/policy_rows.csv');a=pd.read_csv(ROOT/'results/evaluation_audit_rows.csv')
    check('expected_policy_rows',len(d)==16*10*3*len(p['output_methods']))
    check('16_new_final_seeds',set(d.seed)==set(p['test_seeds']))
    check('unique_policy_keys',not d.duplicated(['seed','operator','scenario','label_delay','method']).any())
    check('exact_label_cost',np.allclose(d.label_cost,.1*d.current_label_requests/1024,atol=1e-13,rtol=0))
    check('full_J_ledger',np.allclose(d.objective,d.expected_log_loss+d.waiting_loss+d.label_cost,atol=1e-12,rtol=0))
    check('abstention_labels_charged',np.array_equal(d.paid_but_abstained_labels,np.where(d.adopted,0,d.current_label_requests)))
    check('no_future_truth_live',not d.true_risk_live_input.any() and not d.future_labels_for_decision.any())
    check('historical_labels_separate',set(d[d.method!='fixed_supervised'].historical_channel_labels_required)=={8192} and set(d[d.method!='fixed_supervised'].p0_estimation_labels_required)=={256})
    check('not_total_cost_certificate',not d.total_cost_certificate.any())
    check('supervised_risk_harm_honestly_reported',np.array_equal(d[d.method=='fixed_supervised'].risk_harm_vs_baseline,d[d.method=='fixed_supervised'].expected_log_loss>d[d.method=='fixed_supervised'].baseline_risk+1e-10))
    check('audit_original_delta',np.allclose(a.per_candidate_delta,.05/40,atol=1e-15,rtol=0))
    check('audit_fit_independence',np.array_equal(a.audit_labels,np.where(a.candidate.isin(v11.FIXED),a.budget,a.budget//2)))
    check('audit_no_fit_for_fixed',np.array_equal(a.fit_labels,np.where(a.candidate.isin(v11.FIXED),0,a.budget//2)))
    cases=load_json(ROOT/'results/evaluation_cases.json.gz');traces=load_json(ROOT/'results/policy_traces.json.gz')
    by={(x['seed'],x['operator'],x['scenario']):x for x in cases};valid=True;ledger=True
    for tr in traces:
        case=by[(tr['seed'],tr['operator'],tr['scenario'])]
        requests=[x['requested_labels'] for x in tr['trace']]
        valid &= requests==sorted(set(requests)) and requests[0]==0 and requests[-1]==tr['labels']
        for i,step in enumerate(tr['trace']):valid &= step['elapsed']==i*tr['delay']
        for seg in tr['segments']:
            state=case['states'][str(seg['snapshot_budget'])]
            eligible=[t for t in tr['trace'] if t['requested_labels']==seg['snapshot_budget'] and t['elapsed']<=seg['start']]
            valid &= bool(eligible) and (state['selected']=='baseline' or state['adopted'])
            if eligible:valid &= eligible[0]['forecast_sha256']==state['forecast_sha256']
        ledger &= sum(s['end']-s['start'] for s in tr['segments'])==p['horizon']
        ledger &= all(tr['segments'][i]['end']==tr['segments'][i+1]['start'] for i in range(len(tr['segments'])-1))
    check('paid_registered_prefix_mature_certified_immutable_versions',valid)
    check('service_partition_coverage_no_gap',ledger)
    ix=['seed','operator','scenario','label_delay']
    for x,y in [('early_anchor','frozen_v10'),('v12','v12_no_early')]:
        left=d[d.method==x].set_index(ix).sort_index();right=d[d.method==y].set_index(ix).sort_index()
        for col in ('current_label_requests','response_batches','expected_log_loss','forecast_sha256'):
            check(x+'_same_purchase_'+col,np.array_equal(left[col],right[col]))
        check(x+'_delay0_exact_service',np.allclose(left.xs(0,level='label_delay').objective,right.xs(0,level='label_delay').objective,atol=1e-14,rtol=0))
    primary=pd.read_csv(ROOT/'results/primary_comparisons.csv')
    for delay in p['delays']:
        tab=d[d.label_delay==delay].groupby(['seed','method']).objective.mean().unstack();part=primary[primary.delay==delay];raw=[]
        for row in part.itertuples():
            delta=tab.v12-tab[row.reference];raw.append(float(stats.ttest_1samp(delta,0).pvalue))
            check(f'{delay}_{row.reference}_raw_mean',abs(delta.mean()-row.difference)<1e-12)
            check(f'{delay}_{row.reference}_independent_n',row.n_pairs==16)
            check(f'{delay}_{row.reference}_original_practical_margin',row.practical_margin==.01 and bool(row.practical_mean_improvement)==bool(delta.mean()<=-.01))
        order=np.argsort(raw);adj=np.zeros(len(raw));running=0.
        for i,k in enumerate(order):running=max(running,(len(raw)-i)*raw[k]);adj[k]=min(1.,running)
        check(str(delay)+'_independent_Holm5',np.allclose(adj,part.p_holm,atol=1e-13,rtol=1e-10))
    sources=[load_json(LAB/name) for name in p['reused_training_files']]
    calibration=load_json(ROOT/'development/calibration_cases.json.gz');frozen=load_json(LAB/'v10/signal/development/selected_models.json')
    rebuilt,_,_=train_bundle(sources,calibration,p,frozen)
    check('all_value_models_exact_retraining',rebuilt==load_json(ROOT/'development/all_models.json'))
    provenance=load_json(ROOT/'development/TRAINING_PROVENANCE.json')
    splits=[set(provenance[k]) for k in ['inner_fit_seeds','outer_fit_seeds','inner_calibration_seeds','outer_calibration_seeds']]+[set(p['selection_seeds']),set(p['test_seeds'])]
    check('all_six_statistical_roles_seed_disjoint',all(not splits[i]&splits[j] for i in range(len(splits)) for j in range(i)))
    rep=pd.read_csv(ROOT/'reproduction/policy_rows.csv');original=d[d.seed==p['test_seeds'][0]].reset_index(drop=True)
    numeric=[c for c in rep if pd.api.types.is_numeric_dtype(rep[c])]
    check('first_seed_regeneration_numeric',all(np.allclose(rep[c],original[c],rtol=0,atol=1e-12,equal_nan=True) for c in numeric))
    other=[c for c in rep if c not in numeric]
    check('first_seed_regeneration_metadata',rep[other].fillna('').equals(original[other].fillna('')))
    check('first_seed_generated_cases_exact',load_json(ROOT/'reproduction/evaluation_cases.json.gz')==[c for c in cases if c['seed']==p['test_seeds'][0]])
    check('first_seed_policy_traces_exact',load_json(ROOT/'reproduction/policy_traces.json.gz')==[t for t in traces if t['seed']==p['test_seeds'][0]])
    from run_v12 import check_source
    check_source();check('source_and_dependency_hashes',True)
    lock=load_json(ROOT/'policy_lock.json');check('model_lock_before_final',lock['frozen_utc']<load_json(ROOT/'results/RUN_START.json')['utc'])
    certified=d[d.risk_certificate]
    dump(ROOT/'VERIFICATION.json',dict(passed=len(checks),checks=checks,utc=utc(),final_seed_count=16,
        actual_new_final_observation_cases=len(cases),policy_rows=len(d),audit_rows=len(a),
        nonempty_bounds=int(a.upper.notna().sum()),observed_bound_failures=int((~a.covers).sum()),
        observed_certified_final_harm_rows=int(certified.risk_harm_vs_baseline.sum()),
        observed_certified_service_harm_segments=int(certified.service_harm_segments.sum()),
        independent_actual_regeneration_seeds=[p['test_seeds'][0]],value_models_retrained_exact=True,
        external_data_validation=False,statistical_unit='16 independent seeds, ten correlated cells per seed'))
    print('Final checks passed '+str(len(checks)),flush=True)

if __name__=='__main__':
    try:
        finalcheck() if len(sys.argv)>1 and sys.argv[1]=='final' else precheck()
    except BaseException as exc:
        target=ROOT/('VERIFY_FAILURE_'+utc().replace(':','').replace('.','_')+'.json')
        dump(target,dict(error=str(exc),traceback=traceback.format_exc(),utc=utc()))
        raise
