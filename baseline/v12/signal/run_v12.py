#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import argparse,copy,time,traceback
import numpy as np,pandas as pd
from signal_v12 import *
from analyze_signal import comparison,holm

def freeze_source():
    files=[ROOT/name for name in ('signal_v12.py','run_v12.py','verify_v12.py','protocol.json')]
    old=load_json(LAB/'v11/signal/source_lock.json')
    inherited=dict(old['sha256']);inherited.update(old['inherited_sha256'])
    inherited.update({name:digest(LAB/name) for name in [
        'v11/signal/development/fresh_training_cases.json.gz',
        'v11/signal/development/selected_model.json',
        'v11/signal/development/refit_v9_models.json','v11/signal/development/selection.json']})
    for name,h in inherited.items():
        if digest(LAB/name)!=h:raise AssertionError('Inherited file changed: '+name)
    dump(ROOT/'source_lock.json',dict(frozen_utc=utc(),test_results_seen=False,
        sha256={str(f.relative_to(LAB)):digest(f) for f in files},inherited_sha256=inherited))
    print('Source frozen',flush=True)

def check_source():
    lock=load_json(ROOT/'source_lock.json')
    for group in ('sha256','inherited_sha256'):
        for name,h in lock[group].items():
            if digest(LAB/name)!=h:raise AssertionError('Source changed: '+name)
    return lock

def generate_cases(seeds,p,out,split):
    cases=[];audits=[];streams=[];generation=copy.deepcopy(p)
    generation['budgets']=p['active_budgets']
    for si,seed in enumerate(seeds):
        for op,sc,truth,current,law,p0,counts,unsup in v10.make_episodes(seed,generation):
            case,a=v10.build_case(seed,si%4,op,sc,truth,current,law,p0,counts,unsup,generation)
            cases.append(case);audits.extend(dict(split=split,**x) for x in a)
            streams.append(dict(seed=seed,operator=op,scenario=sc,current=current.tolist(),law=law.tolist(),
                p0=p0.tolist(),event_counts=counts.tolist(),current_sha256=v10.old8.forecast_hash(current),
                truth_for_evaluation_only=truth.tolist()))
        print(f'{split}: generated observation/audit seed {si+1}/{len(seeds)}',flush=True)
    dump_gzip(out/(split+'_cases.json.gz'),cases)
    dump_gzip(out/(split+'_raw_observations.json.gz'),streams)
    pd.DataFrame(audits).to_csv(out/(split+'_audit_rows.csv'),index=False,float_format='%.17g')
    return cases

def development(p,out):
    sources=[load_json(LAB/name) for name in p['reused_training_files']]
    calibration=generate_cases(p['calibration_seeds'],p,out,'calibration')
    frozen=load_json(LAB/'v10/signal/development/selected_models.json')
    bundle,targets,calrows=train_bundle(sources,calibration,p,frozen)
    dump(out/'all_models.json',bundle)
    pd.DataFrame(targets).to_csv(out/'training_policy_targets.csv',index=False,float_format='%.17g')
    pd.DataFrame(calrows).to_csv(out/'calibration_residuals.csv',index=False,float_format='%.17g')
    inner,outer=partition_reused(sources)
    dump(out/'TRAINING_PROVENANCE.json',dict(
        reused_files={name:digest(LAB/name) for name in p['reused_training_files']},
        inner_fit_seeds=sorted({c['seed'] for c in inner}),outer_fit_seeds=sorted({c['seed'] for c in outer}),
        inner_calibration_seeds=p['calibration_seeds'][:16],outer_calibration_seeds=p['calibration_seeds'][16:],
        new_calibration_observations_generated=True,reused_forecast_paths=True,
        newly_fitted_value_models=True,forecast_candidates_retrained=False,
        inherited_bank_labels_per_episode=8192+256,test_results_seen=False))
    selection_cases=generate_cases(p['selection_seeds'],p,out,'selection')
    rows=[];selection={}
    for delay in p['delays']:
        for case in selection_cases:
            baseline=case_path(case,'anchor',frozen,p,delay)
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],delay=delay,
                             kappa=-1.,method='anchor',**evaluate_path(case,baseline,p)))
            for k in p['uncertainty_multipliers']:
                proposed={str(delay):dict(kappa=k,enabled=True)}
                provider=PrefixProvider(case['states'],p['active_budgets'])
                path=run_controller(provider,bundle,proposed,frozen,p,delay)
                rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],delay=delay,
                                 kappa=k,method='candidate',outer_plan=path['outer_plan'],**evaluate_path(case,path,p)))
        frame=pd.DataFrame([r for r in rows if r['delay']==delay])
        scores=frame[frame.method=='candidate'].groupby('kappa').objective.mean()
        best=min(scores.index,key=lambda k:(scores[k],-k))
        anchor=float(frame[frame.method=='anchor'].objective.mean())
        selection[str(delay)]=dict(kappa=float(best),enabled=bool(scores[best]<anchor),
            selection_J=float(scores[best]),anchor_selection_J=anchor,
            score_by_kappa={format(float(k),'g'):float(v) for k,v in scores.items()},
            test_results_seen=False,selected_before_final=True)
        print('SELECTION delay '+str(delay)+': '+json.dumps(selection[str(delay)]),flush=True)
    pd.DataFrame(rows).to_csv(out/'selection_rows.csv',index=False,float_format='%.17g')
    dump(out/'selection.json',selection)
    dump(ROOT/'policy_lock.json',dict(frozen_utc=utc(),test_results_seen=False,
        source_lock_sha256=digest(ROOT/'source_lock.json'),
        model_sha256={str((out/name).relative_to(ROOT)):digest(out/name) for name in ['all_models.json','selection.json','TRAINING_PROVENANCE.json']}))

def summarize(data,out,p):
    metrics=['objective','expected_log_loss','episode_average_log_loss','current_label_requests','response_batches',
             'label_cost','waiting_loss','paid_but_abstained_labels','service_elapsed']
    data.groupby(['operator','scenario','label_delay','method'])[metrics].mean().reset_index().to_csv(out/'policy_summary.csv',index=False,float_format='%.17g')
    seeds=data.groupby(['seed','label_delay','method'])[metrics].mean().reset_index()
    seeds.to_csv(out/'per_seed.csv',index=False,float_format='%.17g')
    data.groupby(['label_delay','method'])[metrics].mean().reset_index().to_csv(out/'overall_summary.csv',index=False,float_format='%.17g')
    primary=[]
    for family in p['primary_families']:
        delay=family['delay'];z=seeds[seeds.label_delay==delay].pivot(index='seed',columns='method',values='objective')
        rr=[]
        for ref in family['references']:
            rr.append(comparison(z.v12,z[ref],scope='signal',family=family['name'],candidate='v12',reference=ref,
                cap=512,delay=delay,metric='objective',practical_margin=.01,
                primary=(delay==0),preregistered_stress=(delay!=0)))
        raw=[r['p_unadjusted'] for r in rr];sign=[r['sign_p'] for r in rr]
        for row,a,b in zip(rr,holm(raw),holm(sign)):
            row.update(p_holm=float(a),p_t=row['p_unadjusted'],p_t_holm=float(a),p_sign=row['sign_p'],p_sign_holm=float(b),
                sign_p_holm=float(b),ci95_low=row['ci95_pointwise_low'],ci95_high=row['ci95_pointwise_high'],
                practical_mean_improvement=row['difference']<=-.01,
                statistically_better=row['difference']<0 and a<.05,
                passed=row['difference']<=-.01 and a<.05)
        primary.extend(rr)
    pd.DataFrame(primary).to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    pairs=[('early_anchor','frozen_v10'),('v12','early_anchor'),('v12','v12_no_early'),
           ('v12','v12_latency_blind'),('v12','v12_guard0'),('v12','v12_no_probe')]
    exploratory=[]
    for delay in p['delays']:
        z=seeds[seeds.label_delay==delay].pivot(index='seed',columns='method',values='objective')
        for a,b in pairs:
            exploratory.append(comparison(z[a],z[b],candidate=a,reference=b,delay=delay,exploratory=True))
    pd.DataFrame(exploratory).to_csv(out/'exploratory_comparisons.csv',index=False,float_format='%.17g')
    return primary

def evaluate_cases(cases,p,out,bundle,selection,frozen):
    refit=load_json(LAB/'v11/signal/development/refit_v9_models.json')
    oldmodel=load_json(LAB/'v11/signal/development/selected_model.json')
    oldselection=load_json(LAB/'v11/signal/development/selection.json')
    rows=[];traces=[];provider_checks=[];diagnostics=[]
    for case in cases:
      for delay in p['delays']:
        paths={}
        for method in p['output_methods']:
            if method=='fixed_supervised':continue
            provider=PrefixProvider(case['states'],p['active_budgets'])
            if method in ('v12','v12_latency_blind','v12_guard0','v12_no_probe'):
                path=run_controller(provider,bundle,selection,frozen,p,delay,
                    valuation_delay=0 if method=='v12_latency_blind' else None,
                    force_kappa=0. if method=='v12_guard0' else None,allow_probe=method!='v12_no_probe')
            elif method=='v12_no_early':
                path=no_early_service(paths['v12'])
            elif method in ('frozen_v10','early_anchor','refit_v9'):
                path=v11.run_legacy_policy(provider,refit if method=='refit_v9' else frozen,p,delay,'legacy',method=='early_anchor')
            elif method=='v11_combined':
                path=v11.run_action_policy(provider,oldmodel,p,delay,True,oldselection['probe_margin'],False)
            elif method in ('fixed_certified','no_query'):
                path=run_plan(provider,'jump512' if method=='fixed_certified' else 'stop',frozen,p,delay)
            else:raise ValueError(method)
            path['delay']=delay;paths[method]=path
            if method!='v12_no_early':
                assert provider.requests==[t['requested_labels'] for t in path['trace']]
                provider_checks.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],
                    delay=delay,method=method,requests=provider.requests,privileged_fields_exposed=False))
            traces.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],label_delay=delay,method=method,**path))
            met=evaluate_path(case,path,p)
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=512,label_delay=delay,
                method=method,baseline_risk=case['baseline_risk'],historical_channel_labels_required=8192,
                p0_estimation_labels_required=256,risk_certificate=True,total_cost_certificate=False,
                true_risk_live_input=False,future_labels_for_decision=0,
                outer_plan=path.get('outer_plan','legacy'),inner_plan=path.get('inner_plan','none'),
                label_cost=p['price']*path['labels']/p['horizon'],
                waiting_loss=met['episode_average_log_loss']-met['expected_log_loss'],**met))
        supervised=case['states']['512']['supervised_risk'];base=case['baseline_risk']
        episode=(delay*base+(p['horizon']-delay)*supervised)/p['horizon']
        rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=512,label_delay=delay,
            method='fixed_supervised',baseline_risk=base,historical_channel_labels_required=0,p0_estimation_labels_required=0,
            risk_certificate=False,total_cost_certificate=False,true_risk_live_input=False,future_labels_for_decision=0,
            outer_plan='supervised512',inner_plan='none',label_cost=p['price']*512/p['horizon'],waiting_loss=episode-supervised,
            objective=episode+p['price']*512/p['horizon'],episode_average_log_loss=episode,expected_log_loss=supervised,
            current_label_requests=512,response_batches=1,service_elapsed=delay,adopted=True,selected_candidate='supervised_all',
            paid_but_abstained_labels=0,forecast_sha256='not_stored_by_inherited_case_builder',
            risk_harm_vs_baseline=supervised>base+1e-10,service_harm_segments=int(supervised>base+1e-10),
            first_deploy_time=delay,probe_count=0))
        diagnostics.extend(diagnostic_rows(case,bundle,selection,frozen,p,delay))
    d=pd.DataFrame(rows)
    d.to_csv(out/'policy_rows.csv',index=False,float_format='%.17g')
    dump_gzip(out/'policy_traces.json.gz',traces)
    dump_gzip(out/'provider_checks.json.gz',provider_checks)
    pd.DataFrame(diagnostics).to_csv(out/'common_state_prediction_rows.csv',index=False,float_format='%.17g')
    summarize(d,out,p)

def run_evaluation(p,out,seeds):
    lock=load_json(ROOT/'policy_lock.json')
    if digest(ROOT/'source_lock.json')!=lock['source_lock_sha256']:raise AssertionError('Source lock changed')
    for name,h in lock['model_sha256'].items():
        if digest(ROOT/name)!=h:raise AssertionError('Locked model changed')
    bundle=load_json(ROOT/'development/all_models.json');selection=load_json(ROOT/'development/selection.json')
    frozen=load_json(LAB/'v10/signal/development/selected_models.json')
    cases=generate_cases(seeds,p,out,'evaluation')
    evaluate_cases(cases,p,out,bundle,selection,frozen)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['freeze','development','evaluate','reproduce'])
    ap.add_argument('--output',type=Path);a=ap.parse_args()
    if a.mode=='freeze':freeze_source();return
    check_source();p=load_json(ROOT/'protocol.json');out=(a.output or ROOT/a.mode).resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('Fresh owned output directory required')
    out.mkdir(parents=True);start=time.perf_counter()
    dump(out/'RUN_START.json',dict(mode=a.mode,utc=utc(),threads=1,source_lock_sha256=digest(ROOT/'source_lock.json')))
    try:
        if a.mode=='development':development(p,out)
        else:run_evaluation(p,out,[p['test_seeds'][0]] if a.mode=='reproduce' else p['test_seeds'])
        dump(out/'runtime.json',dict(completed=True,seconds=time.perf_counter()-start,utc=utc()))
        dump(out/'result_sha256.json',{f.name:digest(f) for f in sorted(out.glob('*.csv'))})
    except BaseException as exc:
        dump(out/'FAILURE.json',dict(error=str(exc),traceback=traceback.format_exc(),utc=utc()));raise

if __name__=='__main__':main()
