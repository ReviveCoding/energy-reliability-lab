#!/usr/bin/env python3
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys
sys.dont_write_bytecode=True
import argparse,json,time,traceback,copy
from pathlib import Path
import numpy as np,pandas as pd
from signal_v11 import *
from analyze_signal import comparison,holm

def prepare():
    if (ROOT/'protocol.json').exists():raise ValueError('Protocol exists')
    old=load_json(LAB/'v10/signal/protocol.json')
    p=copy.deepcopy(old)
    p.update(version='11.0',caps=[512],active_budgets=[0,32,128,512],
        development_seeds=[72103+137*i for i in range(32)],
        selection_seeds=[77103+137*i for i in range(16)],
        test_seeds=[83103+137*i for i in range(16)],debug_seed=99973003,
        practical_margin=.01,penalties=[10.,100.],regret_weights=[0.,1.],probe_margins=[0.,.002],
        reuse_training_file='v10/signal/development/training_cases.json.gz',
        primary_family=dict(name='signal_v11_primary4',references=['frozen_v10','refit_v9','fixed_certified','fixed_supervised'],
            candidate='v11_combined',cap=512,delay=0,metric='objective',practical_margin=.01,
            aggregation='equal ten operator-world cells within seed; paired n16'),
        implementation='One-step candidate information/fitting value heads to all later existing prefixes; regret-weighted ridge surrogate; adaptive batch jump; immutable current certified snapshot while buying; bounded n32 probe selected on development only.',
        training='Frozen v10 64-seed training paths reused plus32 newly generated training seeds. Separate16 new development-selection seeds. Candidate-specific targets use simulation truth only in offline training. Existing v9 baseline refit on the same96 training seeds. Selection considers only rich/split candidate configurations; feature/decomposition2x2 controls use identical chosen penalty and regret weighting.',
        stopping='Only0,32,128,512 active; certificate delta remains allocated over8candidates x original5looks including unused2048. At each paid prefix compare stopping with one-step jumps to every later prefix and replan after arrival. Not globally optimal stopping.',
        latency='Frozen-v10 path fixed early-service ablation changes only service snapshots. Batch-only waits on baseline; combined serves the current certified immutable snapshot until a new prefix arrives, which gets its own original certificate. No input-dependent model gating, no inheritance of a certificate by a fitted update.',
        statistical_contract='16 new seeds; paired t and exact sign separately Holm4 on cap512 delay0 J. Practical mean difference must be <=-.01. Other delays, cells,2x2 and action ablations exploratory. Repeated cells and deterministic reproduction are not additional independent n.',
        references=['https://proceedings.mlr.press/v238/adachi24b.html','https://link.springer.com/article/10.1007/s10994-022-06253-1','https://arxiv.org/abs/1810.08240'])
    for key in ('development_penalties','reprice_grid','freeze','improvement','baselines'):
        p.pop(key,None)
    baseline=load_json(LAB/'v11/RESTORED_BASELINE_SHA256.json')
    found={};seed_keys=('seed','seeds','test_seeds','development_seeds','selection_seeds','debug_seed','final_seeds')
    def collect(obj,path):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if 'seed' in k and isinstance(v,(int,list)):
                    for n in ([v] if isinstance(v,int) else v):
                        if isinstance(n,int):found.setdefault(n,set()).add(path)
                collect(v,path)
        elif isinstance(obj,list):
            for v in obj:collect(v,path)
    for name in baseline:
        if name.endswith('protocol.json') or name.endswith('config.json'):
            try:collect(load_json(LAB/name),name)
            except (ValueError,UnicodeDecodeError):pass
    planned=p['development_seeds']+p['selection_seeds']+p['test_seeds']+[p['debug_seed']]
    collisions={str(n):sorted(found[n]) for n in planned if n in found}
    if collisions:raise AssertionError('Seed collision '+str(collisions))
    dump(ROOT/'SEED_CHECK.json',dict(planned_seeds=planned,old_protocol_seed_values=len(found),
        collisions=collisions,source='all restored protocol/config JSON seed fields; RNG offset inherited2640000000',
        partitions_disjoint=len(set(planned))==len(planned)))
    dump(ROOT/'protocol.json',p)
    print('Prepared protocol and seed check',flush=True)

def freeze_source():
    files=sorted(ROOT.glob('*.py'))+[ROOT/'protocol.json']
    inherited=load_json(LAB/'v10/signal/source_lock.json')['sha256']
    inherited.update({name:digest(LAB/name) for name in [
        'v10/signal/development/training_cases.json.gz','v10/signal/development/selected_models.json',
        'v10/signal/development/refit_v9_models.json']})
    for name,h in inherited.items():
        if digest(LAB/name)!=h:raise AssertionError('Inherited file changed: '+name)
    dump(ROOT/'source_lock.json',dict(frozen_utc=utc(),test_results_seen=False,
        sha256={str(f.relative_to(LAB)):digest(f) for f in files},inherited_sha256=inherited))
    print('Source frozen',flush=True)

def check_source():
    lock=load_json(ROOT/'source_lock.json')
    for key in ('sha256','inherited_sha256'):
        for name,h in lock[key].items():
            if digest(LAB/name)!=h:raise AssertionError('Source changed: '+name)
    return lock

def generate_cases(seeds,protocol,out,split):
    cases=[];audits=[];stream_records=[]
    generation=copy.deepcopy(protocol);generation['budgets']=protocol['active_budgets']
    # Sentinel still allocates alpha across all original five planned looks.
    for si,seed in enumerate(seeds):
        for op,sc,truth,current,law,p0,counts,unsup in v10.make_episodes(seed,generation):
            case,a=v10.build_case(seed,si%4,op,sc,truth,current,law,p0,counts,unsup,generation)
            cases.append(case);audits.extend(dict(split=split,**x) for x in a)
            stream_records.append(dict(seed=seed,operator=op,scenario=sc,current=current.tolist(),
                law=law.tolist(),p0=p0.tolist(),event_counts=counts.tolist(),
                current_sha256=v10.old8.forecast_hash(current),truth_for_evaluation_only=truth.tolist()))
        print(f'{split} observation/audit seed {si+1}/{len(seeds)}',flush=True)
    dump_gzip(out/(split+'_cases.json.gz'),cases)
    dump_gzip(out/(split+'_raw_observations.json.gz'),stream_records)
    pd.DataFrame(audits).to_csv(out/(split+'_audit_rows.csv'),index=False,float_format='%.17g')
    return cases

def development(protocol,out):
    reused=load_json(LAB/protocol['reuse_training_file'])
    fresh=generate_cases(protocol['development_seeds'],protocol,out,'fresh_training')
    selected=generate_cases(protocol['selection_seeds'],protocol,out,'selection')
    training=reused+fresh
    dump(out/'TRAINING_PROVENANCE.json',dict(reused_file=protocol['reuse_training_file'],
        reused_sha256=digest(LAB/protocol['reuse_training_file']),reused_seed_count=len({c['seed'] for c in reused}),
        newly_generated_training_seeds=len(protocol['development_seeds']),new_selection_seeds=len(protocol['selection_seeds']),
        training_case_count=len(training),test_results_seen=False))
    models={};scores=[];target_rows=[]
    for penalty in protocol['penalties']:
      for weight in protocol['regret_weights']:
        for features in ('base','rich'):
          for decomposition in ('total','split'):
            name=configuration_name(features,decomposition,penalty,weight)
            model,targets=train_action_model(training,protocol,features,decomposition,penalty,weight)
            models[name]=model
            if features=='rich' and decomposition=='split':
                target_rows.extend(dict(configuration=name,**x) for x in targets)
                for margin in protocol['probe_margins']:
                    rows=evaluate_model_cases(selected,model,protocol,margin)
                    scores.extend(dict(configuration=name,probe_margin=margin,**r) for r in rows)
            print('Trained '+name,flush=True)
    score=pd.DataFrame(scores)
    grouped=score.groupby(['configuration','probe_margin']).objective.mean().sort_index()
    chosen=grouped.idxmin();model=models[chosen[0]]
    # Same input cases and current information contract for strong refit baseline.
    refit,refit_targets=v10.train(training,protocol,kind='refit_v9',penalty=10.)
    dump(out/'models.json',models);dump(out/'selected_model.json',model);dump(out/'refit_v9_models.json',refit)
    score.to_csv(out/'selection_rows.csv',index=False,float_format='%.17g')
    pd.DataFrame(target_rows).to_csv(out/'training_targets.csv',index=False,float_format='%.17g')
    pd.DataFrame(refit_targets).to_csv(out/'refit_training_targets.csv',index=False,float_format='%.17g')
    selection=dict(configuration=chosen[0],probe_margin=float(chosen[1]),criterion='equal16selection seeds x10cells x3delays at cap512',
        scores=[dict(configuration=a,probe_margin=float(b),objective=float(v)) for (a,b),v in grouped.items()],
        features=model['feature_mode'],decomposition=model['decomposition'],penalty=model['penalty'],regret_weight=model['regret_weight'],
        test_results_seen=False,selected_before_test=True)
    dump(out/'selection.json',selection)
    dump(ROOT/'policy_lock.json',dict(frozen_utc=utc(),test_results_seen=False,source_lock_sha256=digest(ROOT/'source_lock.json'),
        model_sha256={str((out/name).relative_to(ROOT)):digest(out/name) for name in ['models.json','selected_model.json','refit_v9_models.json','selection.json']}))
    print('SELECTED '+str(chosen)+' '+str(float(grouped.min())),flush=True)

def fixed_path(n,delay,protocol,supervised=False):
    return dict(labels=n,batches=int(n>0),final_budget=n,delay=delay,
        segments=[dict(start=0,end=delay if n else 0,snapshot_budget=0),
                  dict(start=delay if n else 0,end=protocol['horizon'],snapshot_budget=n)],trace=[])

def summarize(data,out,protocol):
    metrics=['objective','expected_log_loss','episode_average_log_loss','current_label_requests','response_batches','probe_count']
    data.groupby(['operator','scenario','label_delay','method'])[metrics].mean().reset_index().to_csv(out/'policy_summary.csv',index=False,float_format='%.17g')
    seed=data.groupby(['seed','label_delay','method'])[metrics].mean().reset_index()
    seed.to_csv(out/'per_seed.csv',index=False,float_format='%.17g')
    z=seed[seed.label_delay==0].pivot(index='seed',columns='method',values='objective');primary=[]
    for ref in protocol['primary_family']['references']:
        primary.append(comparison(z.v11_combined,z[ref],candidate='v11_combined',reference=ref,
            family='signal_v11_primary4',cap=512,delay=0,metric='objective',practical_margin=.01))
    p=pd.DataFrame(primary);p['p_holm']=holm(p.p_unadjusted);p['sign_p_holm']=holm(p.sign_p)
    p['practical_mean_improvement']=p.difference<=-.01
    p.to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    extra=[]
    comparisons=[('v11_combined',r) for r in protocol['primary_family']['references']]+[
        ('early_only','frozen_v10'),('batch_only','information_only'),('v11_combined','batch_only'),
        ('v11_combined','early_only'),('information_only','frozen_v10'),
        ('factor_rich_split','factor_rich_total'),('factor_base_split','factor_base_total'),
        ('factor_rich_split','factor_base_split'),('factor_rich_total','factor_base_total'),
        ('no_regret','v11_combined'),('no_probe','v11_combined')]
    for delay in protocol['delays']:
        z=seed[seed.label_delay==delay].pivot(index='seed',columns='method',values='objective')
        for candidate,ref in comparisons:
            extra.append(comparison(z[candidate],z[ref],candidate=candidate,reference=ref,delay=delay,exploratory=True))
    pd.DataFrame(extra).to_csv(out/'exploratory_comparisons.csv',index=False,float_format='%.17g')
    return p

def evaluate_cases(cases,protocol,out,selection,models,refit,frozen):
    model=models[selection['configuration']];margin=selection['probe_margin'];rows=[];traces=[];checks=[];diagnostics=[]
    for case in cases:
      for delay in protocol['delays']:
        specs=[('v11_combined','action',model,True,margin,False),
            ('batch_only','action',model,False,margin,False),
            ('information_only','action',model,False,margin,True),
            ('no_probe','action',model,True,0.,False),
            ('frozen_v10','legacy',frozen,False,0.,False),
            ('early_only','legacy',frozen,True,0.,False),
            ('refit_v9','legacy',refit,False,0.,False)]
        for feature in ('base','rich'):
          for split in ('total','split'):
            name=configuration_name(feature,split,model['penalty'],model['regret_weight'])
            specs.append((f'factor_{feature}_{split}','action',models[name],True,margin,False))
        name=configuration_name('rich','split',model['penalty'],0.)
        specs.append(('no_regret','action',models[name],True,margin,False))
        paths={}
        for method,kind,m,early,probe,sequential in specs:
            provider=PrefixProvider(case['states'],protocol['active_budgets'])
            if kind=='legacy':path=run_legacy_policy(provider,m,protocol,delay,kind,early)
            else:path=run_action_policy(provider,m,protocol,delay,early,probe,sequential)
            path['delay']=delay;paths[method]=path
            assert provider.requests==[x['requested_labels'] for x in path['trace']]
            assert provider.requests[-1]==path['labels']
            checks.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],delay=delay,method=method,
                requested_prefixes=provider.requests,future_reads=0))
            traces.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],label_delay=delay,method=method,**path))
            met=evaluate_path(case,path,protocol)
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=512,label_delay=delay,
                method=method,baseline_risk=case['baseline_risk'],historical_channel_labels_required=8192,
                p0_estimation_labels_required=256,risk_certificate=True,total_cost_certificate=False,
                true_risk_live_input=False,future_labels_for_decision=0,**met))
            # Counterfactual true-risk action regret is an evaluation diagnostic.
            # The controller never receives these values or alternative states.
            if method in ('v11_combined','frozen_v10','batch_only','information_only'):
              for step in path['trace']:
                n=step['requested_labels'];elapsed=step['elapsed'];rn=case['states'][str(n)]['risk']
                actual=[]
                for dest in protocol['active_budgets']:
                    if dest<=n:continue
                    rm=case['states'][str(dest)]['risk']
                    net=(protocol['horizon']-elapsed-delay)/protocol['horizon']*(rn-rm)-protocol['price']*(dest-n)/protocol['horizon']
                    if not early:net-=delay*(case['baseline_risk']-rn)/protocol['horizon']
                    actual.append((dest,net))
                best=max([0.]+[v for _,v in actual]);chosen=step['next_budget']
                chosen_gain=next((v for d,v in actual if d==chosen),0.)
                diagnostics.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],method=method,
                    delay=delay,n=n,stopped=chosen is None,chosen=chosen,best_one_step_gain=best,
                    action_regret=best-chosen_gain,false_abandonment=chosen is None and best>0,
                    evaluation_truth_only=True))
        # Early-service ablation keeps the original purchases exactly fixed.
        assert [x['requested_labels'] for x in paths['early_only']['trace']]==[x['requested_labels'] for x in paths['frozen_v10']['trace']]
        for method,n in [('fixed_certified',512),('no_query',0)]:
            path=fixed_path(n,delay,protocol);met=evaluate_path(case,path,protocol)
            rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=512,label_delay=delay,
                method=method,baseline_risk=case['baseline_risk'],historical_channel_labels_required=8192,
                p0_estimation_labels_required=256,risk_certificate=True,total_cost_certificate=False,
                true_risk_live_input=False,future_labels_for_decision=0,**met))
        supervised=case['states']['512']['supervised_risk'];base=case['baseline_risk']
        episode=(delay*base+(protocol['horizon']-delay)*supervised)/protocol['horizon']
        rows.append(dict(seed=case['seed'],operator=case['operator'],scenario=case['scenario'],cap=512,label_delay=delay,
            method='fixed_supervised',baseline_risk=base,historical_channel_labels_required=0,p0_estimation_labels_required=0,
            risk_certificate=False,total_cost_certificate=False,true_risk_live_input=False,future_labels_for_decision=0,
            objective=episode+protocol['price']*512/protocol['horizon'],episode_average_log_loss=episode,expected_log_loss=supervised,
            current_label_requests=512,response_batches=1,service_elapsed=delay,adopted=True,selected_candidate='supervised_all',
            paid_but_abstained_labels=0,forecast_sha256='not_stored_by_inherited_case_builder',
            risk_harm_vs_baseline=False,service_harm_segments=0,first_deploy_time=delay,probe_count=0))
    data=pd.DataFrame(rows);data.to_csv(out/'policy_rows.csv',index=False,float_format='%.17g')
    dump_gzip(out/'policy_traces.json.gz',traces);dump_gzip(out/'provider_checks.json.gz',checks)
    pd.DataFrame(diagnostics).to_csv(out/'action_regret_diagnostics.csv',index=False,float_format='%.17g')
    p=summarize(data,out,protocol)
    dump(out/'evaluation_checks.json',dict(rows=len(data),methods=sorted(data.method.unique()),seed_count=len({c['seed'] for c in cases}),
        provider_checks=len(checks),risk_harm_rows=int(data.risk_harm_vs_baseline.sum()),
        service_harm_segments=int(data.service_harm_segments.sum()),truth_live_inputs=0,future_label_live_inputs=0,
        fresh_observations_and_audits=True,policy_evaluation='observable-prefix provider on newly generated cases'))
    return data

def run_evaluation(protocol,out,seeds,replay_cases=None):
    lock=load_json(ROOT/'policy_lock.json')
    if digest(ROOT/'source_lock.json')!=lock['source_lock_sha256']:raise AssertionError('Source lock changed')
    for name,h in lock['model_sha256'].items():
        if digest(ROOT/name)!=h:raise AssertionError('Model changed')
    selection=load_json(ROOT/'development/selection.json');models=load_json(ROOT/'development/models.json')
    refit=load_json(ROOT/'development/refit_v9_models.json');frozen=load_json(LAB/'v10/signal/development/selected_models.json')
    cases=generate_cases(seeds,protocol,out,'evaluation') if replay_cases is None else replay_cases
    return evaluate_cases(cases,protocol,out,selection,models,refit,frozen)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['prepare','freeze','development','evaluate','debug','reproduce'])
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.mode=='prepare':prepare();return
    if args.mode=='freeze':freeze_source();return
    p=load_json(ROOT/'protocol.json');check_source()
    out=(args.output or ROOT/args.mode).resolve()
    if not out.is_relative_to(ROOT) or out.exists():raise ValueError('Fresh v11/signal output required')
    out.mkdir(parents=True);start=time.perf_counter()
    dump(out/'RUN_START.json',dict(mode=args.mode,utc=utc(),source_sha256=digest(ROOT/'source_lock.json'),threads=1))
    try:
        if args.mode=='development':development(p,out)
        elif args.mode=='debug':run_evaluation(p,out,[p['debug_seed']])
        elif args.mode=='reproduce':run_evaluation(p,out,[p['test_seeds'][0]])
        else:run_evaluation(p,out,p['test_seeds'])
        dump(out/'runtime.json',dict(seconds=time.perf_counter()-start,completed=True))
        dump(out/'result_sha256.json',{f.name:digest(f) for f in sorted(out.glob('*.csv'))})
    except BaseException as exc:
        dump(out/'FAILURE.json',dict(error=str(exc),traceback=traceback.format_exc(),utc=utc()));raise

if __name__=='__main__':main()
