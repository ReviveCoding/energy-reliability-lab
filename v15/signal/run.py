#!/usr/bin/env python3
"""Run registered development, selection, lock, and one final evaluation."""
from __future__ import annotations
import argparse, copy, datetime, gzip, hashlib, importlib.metadata, json, os, platform, sys, time
from pathlib import Path
from methods import (ROOT,BASE,v12,np,MODES,baseline_assets,train_model,run_controller,candidate_decomposition,frozen_v14_assets,run_frozen_v14,frozen_v14)
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/v15/signal'
REGISTRY=ROOT/'config/v15_seed_registry.json'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(obj):
    if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items() if not k.startswith('_cache')}
    if isinstance(obj,(list,tuple)): return [clean(v) for v in obj]
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    if isinstance(obj,Path): return str(obj)
    return obj


def dump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    raw=(json.dumps(clean(obj),indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    path.write_bytes(gzip.compress(raw,mtime=0) if path.suffix=='.gz' else raw)


def load(path):
    path=Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix=='.gz' else path.read_bytes())


def protocol():
    return load(HERE/'protocol.json')


def environment():
    return {'python':sys.version,'platform':platform.platform(),
            'packages':{n:importlib.metadata.version(n) for n in ('numpy','scipy','pandas','scikit-learn','joblib','threadpoolctl')},
            'threads':1}


def verify_baseline():
    manifest=load(ROOT/'config/frozen_files.json')
    mismatches=[name for name,info in manifest.items() if sha(ROOT/name)!=info['sha256']]
    if mismatches: raise AssertionError('Frozen baseline mismatch: '+str(mismatches))
    return {'verified_files':len(manifest),'manifest_sha256':sha(ROOT/'config/frozen_files.json')}


def generation_protocol(p,phase):
    generation=copy.deepcopy(p)
    generation['budgets']=p['active_budgets']
    # The historical generator adds operator offsets to the scalar seed.
    # Explicit phase namespaces prevent a registry phase gap from aliasing it.
    generation['offset']=p['offset']+p['phase_rng_offsets'][phase]
    return generation


def generate(seeds,p,phase,out):
    out.mkdir(parents=True,exist_ok=True)
    cases_file=out/'cases.json.gz'
    if cases_file.exists():
        cases=load(cases_file)
        if sorted({c['seed'] for c in cases})!=sorted(seeds): raise AssertionError('Cache seed mismatch')
        return cases
    cases=[]; audits=[]; generation=generation_protocol(p,phase)
    for si,seed in enumerate(seeds):
        for op,scenario,truth,current,law,p0,counts,unsup in v12.v10.make_episodes(seed,generation):
            case,a=v12.v10.build_case(seed,si%4,op,scenario,truth,current,law,p0,counts,unsup,generation)
            cases.append(case); audits.extend(a)
        print(f'{phase}: observation seed {si+1}/{len(seeds)}',flush=True)
    dump(cases_file,cases)
    pd.DataFrame(audits).to_csv(out/'audit_rows.csv',index=False,float_format='%.17g')
    dump(out/'GENERATION.json',{'phase':phase,'seeds':seeds,'utc':now(),'case_sha256':sha(cases_file),
                               'frozen_baseline':verify_baseline(),'risk_exposed_to_online_controller':False,
                               'generator_offset':generation['offset'],'phase_rng_namespace':p['phase_rng_offsets'][phase]})
    return cases


def metrics(case,path,p):
    value=v12.evaluate_path(case,path,p)
    value['label_cost']=p['price']*path['labels']/p['horizon']
    value['waiting_loss']=value['episode_average_log_loss']-value['expected_log_loss']
    value['wrong_early_stop']=bool(path['labels']<512 and not value['adopted'] and
        ((p['horizon']-path['delay'])/p['horizon']*(case['baseline_risk']-case['states']['512']['risk'])
         -p['price']*512/p['horizon'])>0)
    value['excess_acquisition']=bool(path['labels']>0 and value['objective']>=case['baseline_risk'])
    if abs(value['objective']-value['episode_average_log_loss']-value['label_cost'])>1e-12:
        raise AssertionError('Label cost not reconciled')
    if sum(s['end']-s['start'] for s in path['segments'])!=p['horizon']:
        raise AssertionError('Service horizon not reconciled')
    diag=path.get('v14_diagnostics',[])
    value['supported_points']=sum(d.get('support',{}).get('supported',False) for d in diag)
    value['decision_points']=len(diag)
    value['fallback_points']=sum(d.get('choice')=='reference' or d.get('enabled') is False for d in diag)
    return value


def evaluate(cases,p,model,selected,out):
    bundle,oldselection,frozen=baseline_assets(); rows=[]; traces=[]; old_assets=frozen_v14_assets()
    refit=load(BASE/'v11/signal/development/refit_v9_models.json')
    oldmodel=load(BASE/'v11/signal/development/selected_model.json')
    legacyselection=load(BASE/'v11/signal/development/selection.json')
    for ci,case in enumerate(cases):
        for delay in p['delays']:
            paths={}
            for method in p['output_methods']:
                if method=='fixed_supervised': continue
                provider=v12.PrefixProvider(case['states'],p['active_budgets'])
                if method in ('v12','v12_latency_blind','v12_guard0','v12_no_probe'):
                    path=v12.run_controller(provider,bundle,oldselection,frozen,p,delay,
                        valuation_delay=0 if method=='v12_latency_blind' else None,
                        force_kappa=0. if method=='v12_guard0' else None,
                        allow_probe=method!='v12_no_probe')
                elif method=='v12_no_early':
                    path=v12.no_early_service(paths['v12'])
                elif method in ('frozen_v10','early_anchor','refit_v9'):
                    path=v12.v11.run_legacy_policy(provider,refit if method=='refit_v9' else frozen,p,delay,'legacy',method=='early_anchor')
                elif method=='v11_combined':
                    path=v12.v11.run_action_policy(provider,oldmodel,p,delay,True,legacyselection['probe_margin'],False)
                elif method.startswith('voi_'):
                    if method=='voi_safe':
                        path=run_frozen_v14(provider,p,delay,bundle,oldselection,frozen,old_assets)
                    else:
                        path=frozen_v14.run_controller(provider,old_assets[0],p,delay,method.split('_',1)[1],bundle,oldselection,frozen,True)
                elif method in MODES or method=='component_safe':
                    choice=selected[str(delay)] if method=='component_safe' else {'mode':method,'enabled':True}
                    if choice['mode']=='v14':
                        path=run_frozen_v14(provider,p,delay,bundle,oldselection,frozen,old_assets)
                    else:
                        path=run_controller(provider,model,p,delay,choice['mode'],bundle,oldselection,frozen,choice['enabled'])
                else:
                    path=v12.run_plan(provider,'jump512' if method=='fixed_certified' else 'stop',frozen,p,delay)
                path['delay']=delay
                paths[method]=path
                requests=provider.requests if method!='v12_no_early' else [t['requested_labels'] for t in path['trace']]
                if requests!=[t['requested_labels'] for t in path['trace']]:
                    raise AssertionError('Paid request trace mismatch')
                rows.append({'seed':case['seed'],'operator':case['operator'],'scenario':case['scenario'],
                             'delay':delay,'method':method,'baseline_risk':case['baseline_risk'],
                             'historical_channel_labels_required':8192,'p0_estimation_labels_required':256,
                             'true_risk_live_input':False,'risk_certificate':True,
                             **metrics(case,path,p)})
                traces.append({'seed':case['seed'],'operator':case['operator'],'scenario':case['scenario'],
                               'delay':delay,'method':method,'requests':requests,**path})
            baseline=case['baseline_risk']; risk=case['states']['512']['supervised_risk']
            episode=(delay*baseline+(p['horizon']-delay)*risk)/p['horizon']
            cost=p['price']*512/p['horizon']
            rows.append({'seed':case['seed'],'operator':case['operator'],'scenario':case['scenario'],
                         'delay':delay,'method':'fixed_supervised','baseline_risk':baseline,
                         'historical_channel_labels_required':0,'p0_estimation_labels_required':0,
                         'true_risk_live_input':False,'objective':episode+cost,
                         'episode_average_log_loss':episode,'expected_log_loss':risk,'label_cost':cost,
                         'waiting_loss':episode-risk,'current_label_requests':512,'response_batches':1,
                         'adopted':True,'selected_candidate':'supervised_all','wrong_early_stop':False,
                         'excess_acquisition':episode+cost>=baseline,'risk_certificate':False,
                         'supported_points':0,'decision_points':0,'fallback_points':0})
        if (ci+1)%10==0: print(f'evaluated {ci+1}/{len(cases)} cases',flush=True)
    frame=pd.DataFrame(rows); out.mkdir(parents=True,exist_ok=True)
    frame.to_csv(out/'rows.csv',index=False,float_format='%.17g')
    numeric=frame.select_dtypes(include=['number','bool']).columns.difference(['seed','delay'])
    frame.groupby(['seed','delay','method'])[numeric].mean().reset_index().to_csv(out/'per_seed.csv',index=False,float_format='%.17g')
    dump(out/'traces.json.gz',traces)
    return frame


def choose_selection(frame,p):
    selected={}
    for delay in p['delays']:
        f=frame[frame.delay==delay];means=f.groupby('method').objective.mean()
        pivot=f.pivot(index=['seed','operator','scenario'],columns='method',values='objective')
        stable=f[f.scenario.isin(['stable','same_events_law_shift'])].groupby('method').objective.mean()
        harms={mode:float((pivot[mode]-pivot.v12).groupby(['operator','scenario']).mean().max()) for mode in MODES}
        eligible=[mode for mode in MODES if means[mode]<means.voi_safe-1e-12 and stable[mode]<=stable.voi_safe+1e-12 and harms[mode]<=.02]
        mode=min(eligible,key=lambda name:(means[name],name!='split_guard')) if eligible else 'v14'
        selected[str(delay)]=dict(mode=mode,enabled=True,v14_J=float(means.voi_safe),
            candidate_J=float(means[mode] if mode!='v14' else means.voi_safe),eligible_modes=eligible,
            max_cell_harms=harms,selection_seeds=p['seed_splits']['selection'],final_results_seen=False,
            stable_full_law_J={name:float(stable[name]) for name in list(MODES)+['voi_safe']})
    return selected


def source_files():
    return [*sorted(HERE.glob('*.py')),*sorted((HERE/'frozen_v14').glob('*')),ROOT/'v14/signal/methods.py',HERE/'protocol.json',REGISTRY,
            ROOT/'plans/v15-signal-component-value.md',ROOT/'config/frozen_files.json']


def lock():
    lock_path=HERE/'LOCK.json'
    if lock_path.exists(): raise RuntimeError('Lock already exists; never silently replace a pre-final lock')
    tests=load(OUT/'TESTS.json')
    if not tests['passed']: raise AssertionError('Tests failed')
    if tests['source_sha256']!={str(p.relative_to(ROOT)):sha(p) for p in source_files()}:
        raise AssertionError('Source changed after tests')
    selection=load(OUT/'selection.json')
    data={'locked_utc':now(),'final_results_seen':False,'baseline':verify_baseline(),
          'environment':environment(),'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_files()},
          'artifact_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()},
          'selection':selection,'seed_splits':protocol()['seed_splits']}
    dump(lock_path,data)
    print('LOCKED '+sha(lock_path),flush=True)


def verify_lock():
    data=load(HERE/'LOCK.json')
    for group in ('source_sha256','artifact_sha256'):
        for name,digest in data[group].items():
            if sha(ROOT/name)!=digest: raise AssertionError('Locked file changed: '+name)
    if environment()!=data['environment']: raise AssertionError('Locked execution environment differs')
    verify_baseline()
    return data


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['development','selection','lock','final'])
    a=parser.parse_args(); p=protocol(); OUT.mkdir(parents=True,exist_ok=True)
    if a.phase=='lock': lock(); return
    start=time.time()
    if a.phase=='final':
        saved=verify_lock()
        receipt=OUT/'FINAL_STARTED.json'
        with receipt.open('x') as h:
            json.dump({'utc':now(),'lock_sha256':sha(HERE/'LOCK.json'),'seeds':p['seed_splits']['final']},h,indent=2)
        phaseout=OUT/'final'
        if phaseout.exists(): raise AssertionError('Final output already exists')
        cases=generate(p['seed_splits']['final'],p,'final',phaseout)
        model=load(OUT/'model.json.gz'); selected=load(OUT/'selection.json')
        frame=evaluate(cases,p,model,selected,phaseout)
        dump(OUT/'FINAL_COMPLETED.json',{'utc':now(),'elapsed_seconds':time.time()-start,
                                      'rows':len(frame),'lock_sha256':sha(HERE/'LOCK.json'),
                                      'result_sha256':sha(phaseout/'per_seed.csv')})
        return
    if (OUT/(a.phase.upper()+'_COMPLETED.json')).exists(): raise RuntimeError('Completed stage cannot be rerun')
    dump(OUT/(a.phase.upper()+'_STARTED.json'),{'utc':now(),'source_sha256':{str(path.relative_to(ROOT)):sha(path) for path in source_files()},'seeds':p['seed_splits'][a.phase]})
    cases=generate(p['seed_splits'][a.phase],p,a.phase,OUT/a.phase)
    if a.phase=='development':
        reused=[]
        for name in p['reused_training_files']: reused.extend(load(BASE/name))
        if set(c['seed'] for c in reused)&set(sum(p['seed_splits'].values(),[])):
            raise AssertionError('Historical training seed overlap')
        bundle,selected,frozen=baseline_assets()
        training=reused+cases
        model=train_model(training,cases,p,bundle,selected,frozen)
        dump(OUT/'model.json.gz',model)
        pd.DataFrame(candidate_decomposition(training)).to_csv(OUT/'training_value_decomposition.csv',index=False,float_format='%.17g')
        provisional={str(d):{'mode':'split_guard','enabled':True} for d in p['delays']}
        evaluate(cases,p,model,provisional,OUT/'development')
        dump(OUT/'TRAINING_PROVENANCE.json',{'v15_training_seeds':p['seed_splits']['development'],
            'historical_training_seeds':sorted({c['seed'] for c in reused}),
            'historical_inputs':{str((BASE/n).relative_to(ROOT)):sha(BASE/n) for n in p['reused_training_files']},
            'new_training_cases':len(cases),'historical_cases':len(reused),'final_results_seen':False})
    else:
        model=load(OUT/'model.json.gz')
        provisional={str(d):{'mode':'split_guard','enabled':True} for d in p['delays']}
        frame=evaluate(cases,p,model,provisional,OUT/'selection')
        selected=choose_selection(frame,p); dump(OUT/'selection.json',selected)
        # Re-express the chosen wrapper on the same selection observations.
        # This is selection accounting, never an additional independent sample.
        evaluate(cases,p,model,selected,OUT/'selection')
        print(json.dumps(selected,indent=2),flush=True)
    dump(OUT/(a.phase.upper()+'_COMPLETED.json'),{'utc':now(),'elapsed_seconds':time.time()-start,
                                               'seeds':p['seed_splits'][a.phase]})


if __name__=='__main__': main()
