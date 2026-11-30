"""Execute Physical v4 only after protocol/source locking; output must be fresh."""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import time
import traceback
import unittest
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
from threadpoolctl import threadpool_info
import core
import legacy_v3 as legacy
import reference_v1 as ref
import test_invariants

HERE=Path(__file__).resolve().parent
DEPLOY_METRICS=['response_mae_kwh','response_mse_kwh2','trajectory_mae_kwh','operating_violation_rate','capacity_violation_rate','increment_violation_rate']
MENU_METRICS=['candidate_mse_kwh2','reference_mse_kwh2','deployed_mse_kwh2','deployed_mae_kwh','true_mse_difference','estimated_mse_difference','standard_error','upper_mse_difference','accepted','false_adoption','missed_practical_improvement','upper_covers_true_difference']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def digest(value):return hashlib.sha256(json.dumps(clean(value),sort_keys=True).encode()).hexdigest()


def random(cfg,seed,stream):return np.random.default_rng(np.random.SeedSequence([cfg['seed_entropy'],seed,stream]))


def model_record(model):return {'kind':model.kind,'coefficients':model.coefficients.tolist(),'constrained':model.constrained,'constraint_min_slack':model.constraint_min_slack}


def query_records(suite,seed,mechanism,ids,values):
    return [{'suite':suite,'seed':seed,'mechanism':mechanism,'observation_id':key,'observed_residual_kwh':float(y)} for key,y in zip(ids,values)]


def menu_metrics(candidate,reference,truth,decision,margin):
    cand=float(np.mean((candidate-truth)**2));old=float(np.mean((reference-truth)**2))
    delta=cand-old;accepted=bool(decision['accepted']);deployed=candidate if accepted else reference
    return {'candidate_mse_kwh2':cand,'reference_mse_kwh2':old,
        'deployed_mse_kwh2':float(np.mean((deployed-truth)**2)),'deployed_mae_kwh':float(abs(deployed-truth).mean()),
        'true_mse_difference':delta,**decision,'false_adoption':bool(accepted and delta>=-margin),
        'missed_practical_improvement':bool(not accepted and delta < -margin),
        'upper_covers_true_difference':bool(decision['upper_mse_difference']>=delta-1e-12)}


def deployment_seed(cfg,seed):
    sigma=cfg['pair_noise_std_kwh'];ns=ref.anchor_system()[-1];maximum=max(cfg['total_budgets'])
    bank=ref.make_bank(random(cfg,seed,10),cfg['candidate_pairs'])
    design=ref.make_bank(random(cfg,seed,11),cfg['unlabeled_design_pairs'])
    x,a=legacy.response_basis(bank,ns);xd,ad=legacy.response_basis(design,ns)
    gamma,orthogonality=legacy.residualize(xd,ad)
    initial=random(cfg,seed,12).choice(len(bank.s0),2,replace=False)
    selected=legacy.select_ted(x,xd,maximum,initial,sigma)
    admission_bank=ref.make_bank(random(cfg,seed,13),maximum//3)
    xa,aa=legacy.response_basis(admission_bank,ns)
    witness_name,witness,witness_audit=legacy.select_diagnostic(ns,sigma,cfg['witness_margin'])
    xw,aw=legacy.response_basis(witness,ns)
    fit_noise=random(cfg,seed,14).normal(0,sigma,maximum)
    diagnostic_noise=random(cfg,seed,15).normal(0,sigma,maximum//3)
    admission_noise=random(cfg,seed,16).normal(0,sigma,maximum//3)
    rows,audits,queries,costs,models,selections=[],[],[],[],[],[];pending=[]
    for mechanism,strength in cfg['mechanisms'].items():
        y=legacy.residual_response(legacy.subset(bank,selected),strength)+fit_noise
        dy=legacy.residual_response(witness,strength)[0]+diagnostic_noise
        ay=legacy.residual_response(admission_bank,strength)+admission_noise
        queries+=query_records('deployment',seed,mechanism,[f'fit:{int(i)}' for i in selected],y)
        queries+=query_records('deployment',seed,mechanism,[f'diagnostic:{j}' for j in range(len(dy))],dy)
        queries+=query_records('deployment',seed,mechanism,[f'admission:{j}' for j in range(len(ay))],ay)
        for budget in cfg['total_budgets']:
            ids=selected[:budget];bfit=legacy.subset(bank,ids);z=core.gray_response(bfit)
            methods={
                'frozen_base':core.Model('old',np.zeros(x.shape[1])),
                'old_all_fit':core.fit_old(x[ids],y[:budget],sigma),
                'old_area_all_fit':core.fit_area(x[ids],a[ids],y[:budget],sigma,gamma,cfg['area_penalty']),
                'gray3_constrained':core.fit_gray(z[:,:3],y[:budget],sigma,cfg['gray_box'],True,cfg['area_penalty']),
                'gray4_constrained':core.fit_gray(z,y[:budget],sigma,cfg['gray_box'],True,cfg['area_penalty']),
                'gray4_unconstrained':core.fit_gray(z,y[:budget],sigma,cfg['gray_box'],False,cfg['area_penalty'])}
            stages={name:{'fit':[f'fit:{int(i)}' for i in ids]} for name in methods if name!='frozen_base'}
            metadata={name:{'n_diagnostic_pairs':0,'n_fit_only_pairs':budget if name!='frozen_base' else 0,'n_admission_pairs':0,
                'diagnostic_detected':None,'admission_passed':None} for name in methods}
            for allocation,spec in cfg['allocations'].items():
                nd=budget*spec['diagnostic_numerator']//spec['diagnostic_denominator'];na=budget//3;nf=budget-nd-na
                fit_ids=selected[:nf]
                sx=np.vstack([x[fit_ids],np.repeat(xw,nd,axis=0)])
                sa=np.r_[a[fit_ids],np.repeat(aw,nd)];sy=np.r_[y[:nf],dy[:nd]]
                old=core.fit_old(sx,sy,sigma);new=core.fit_area(sx,sa,sy,sigma,gamma,cfg['area_penalty'])
                old_prediction=core.prediction(old,legacy.subset(admission_bank,np.arange(na)),ns)
                new_prediction=core.prediction(new,legacy.subset(admission_bank,np.arange(na)),ns)
                chosen,records=legacy.admission({cfg['area_penalty']:new_prediction},old_prediction,ay[:na],cfg['admission_alpha'],cfg['practical_mse_margin_kwh2'])
                diagnosis=legacy.diagnose(dy[:nd],sigma,cfg['diagnostic_alpha']);passed=chosen is not None
                variants={'old':old,'area':new,'detect_admit':new if passed and diagnosis['diagnostic_detected'] else old,'admit_only':new if passed else old}
                stage={'diagnostic_and_fit':[f'diagnostic:{j}' for j in range(nd)],'fit':[f'fit:{int(i)}' for i in fit_ids],
                    'admission':[f'admission:{j}' for j in range(na)]}
                for suffix,model in variants.items():
                    name=f'{allocation}_{suffix}';methods[name]=model;stages[name]=stage
                    metadata[name]={'n_diagnostic_pairs':nd,'n_fit_only_pairs':nf,'n_admission_pairs':na,
                        'diagnostic_detected':bool(diagnosis['diagnostic_detected']),'admission_passed':passed}
                audits.append({'suite':'deployment','seed':seed,'mechanism':mechanism,'total_budget':budget,'allocation':allocation,
                    'n_fit_only_pairs':nf,'n_admission_pairs':na,**diagnosis,**records[0],
                    'fit_ids_sha256':digest(stage['diagnostic_and_fit']+stage['fit']),'admission_ids_sha256':digest(stage['admission'])})
            if set(methods)!=set(cfg['deployment_methods']):raise AssertionError('Method registry mismatch')
            for name in cfg['deployment_methods']:
                model=methods[name];nobs=0 if name=='frozen_base' else budget
                meta={'suite':'deployment','seed':seed,'mechanism':mechanism,'strength':strength,'total_budget':budget,'method':name,
                    'n_observed_pairs':nobs,'n_physical_rollouts':2*nobs,'n_target_labels':0,'area_active':model.kind in ('old_area','gray4'),
                    'model_kind':model.kind,'constraint_min_slack':model.constraint_min_slack,**metadata[name]}
                pending.append((meta,model));selections.append(meta)
                models.append({**meta,**model_record(model),'model_sha256':digest(model_record(model))})
                if nobs:costs+=core.cost_rows('deployment',seed,mechanism,budget,name,stages[name])
    # Continuous-distribution test bank is instantiated only after every fitting/admission decision.
    test=ref.make_bank(random(cfg,seed,30),cfg['test_pairs_per_cell'])
    for cell,(b,degraded) in legacy.factorial_banks(test).items():
        core.validate_bank_box(b,cfg['gray_box'])
        for meta,model in pending:rows.append({**meta,'cell':cell,**core.evaluate(model,b,meta['strength'],degraded,ns)})
    design_audit={'suite':'deployment','seed':seed,'gamma':gamma,'orthogonality':orthogonality,'selected_ids':selected,
        'all_fit_methods_share_query_ids':True,'witness':witness_name,'witness_candidates':witness_audit,
        'query_selection_used_outcomes':False,'test_instantiated_after_decisions':True}
    return rows,audits,queries,costs,models,selections,[design_audit]


def replication_seed(cfg,seed):
    sigma=cfg['pair_noise_std_kwh'];maximum=max(cfg['total_budgets']);ns=ref.anchor_system()[-1]
    bank=ref.make_bank(random(cfg,seed,110),cfg['candidate_pairs'])
    design=ref.make_bank(random(cfg,seed,111),cfg['unlabeled_design_pairs'])
    x,a=legacy.response_basis(bank,ns);xd,ad=legacy.response_basis(design,ns)
    gamma,_=legacy.residualize(xd,ad);initial=random(cfg,seed,112).choice(len(bank.s0),2,replace=False)
    selected=legacy.select_ted(x,xd,maximum//2,initial,sigma)
    menu=ref.make_bank(random(cfg,seed,113),cfg['replication']['menu_size']);k=len(menu.s0);p=np.full(k,1/k)
    fit_noise=random(cfg,seed,114).normal(0,sigma,len(selected))
    rows,audits,queries,costs,models,selections,designs=[],[],[],[],[],[],[]
    for mechanism,strength in cfg['mechanisms'].items():
        y=legacy.residual_response(legacy.subset(bank,selected),strength)+fit_noise
        queries+=query_records('replication',seed,mechanism,[f'fit:{int(i)}' for i in selected],y)
        frozen=[]
        for budget in cfg['total_budgets']:
            nf=budget//2;na=budget-nf;ids=selected[:nf]
            old=core.fit_old(x[ids],y[:nf],sigma);new=core.fit_area(x[ids],a[ids],y[:nf],sigma,gamma,cfg['area_penalty'])
            po=core.prediction(old,menu,ns);pn=core.prediction(new,menu,ns)
            frozen_hash=digest({'reference':model_record(old),'candidate':model_record(new)})
            for method in cfg['replication']['methods']:
                counts=core.allocate_replications(p,pn-po,sigma,na,method)
                frozen.append((budget,method,counts,old,new,po,pn,frozen_hash,ids))
        # Menu outcomes are generated only after both allocations and all frozen models exist.
        maximum_reps=max(int(item[2].max()) for item in frozen)
        truth=legacy.residual_response(menu,strength)
        noise=random(cfg,seed,115).normal(0,sigma,(k,maximum//2))
        observations=truth[:,None]+noise
        queries+=query_records('replication',seed,mechanism,[f'menu:{i}:{j}' for i in range(k) for j in range(maximum_reps)],observations[:,:maximum_reps].reshape(-1))
        for budget,method,counts,old,new,po,pn,frozen_hash,ids in frozen:
            means=np.array([observations[i,:count].mean() for i,count in enumerate(counts)])
            decision=core.frozen_contrast(pn,po,means,counts,p,sigma,cfg['admission_alpha'],cfg['practical_mse_margin_kwh2'])
            meta={'suite':'replication','seed':seed,'mechanism':mechanism,'total_budget':budget,'cell':'fixed_source_menu','method':method,
                'n_observed_pairs':budget,'n_physical_rollouts':2*budget,'n_target_labels':0,'menu_size':k,'frozen_model_sha256':frozen_hash,
                'fixed_design_before_menu_labels':True,'certificate_scope':'finite_menu','n_fit_only_pairs':len(ids),'n_admission_pairs':int(counts.sum())}
            rows.append({**meta,**menu_metrics(pn,po,truth,decision,cfg['practical_mse_margin_kwh2'])})
            stage={'fit':[f'fit:{int(i)}' for i in ids],'independent_certificate':[f'menu:{i}:{j}' for i,count in enumerate(counts) for j in range(count)]}
            costs+=core.cost_rows('replication',seed,mechanism,budget,method,stage)
            selections.append({**meta,'accepted':decision['accepted']})
            models.append({**meta,'reference':model_record(old),'candidate':model_record(new)})
            for i,count in enumerate(counts):
                audits.append({**meta,'menu_index':i,'weight':p[i],'candidate_minus_reference':pn[i]-po[i],'pair_sigma':sigma,'replications':int(count),
                    'mean_observation':means[i]})
            designs.append({**meta,'counts':counts,'design_sha256':digest(counts),'allocation_uses_menu_outcomes':False})
    return rows,audits,queries,costs,models,selections,designs


def moment_seed(cfg,seed):
    sigma=cfg['pair_noise_std_kwh'];maximum=max(cfg['total_budgets'])
    menu=ref.make_bank(random(cfg,seed,210),cfg['moment']['menu_size']);z=core.gray_response(menu);k=len(menu.s0);p=np.full(k,1/k)
    # All count vectors, features and weights are determined before any outcomes.
    counts_by_budget={b:np.full(k,b//k,dtype=int) for b in cfg['total_budgets']}
    if any(int(counts.sum())!=budget or (counts%2).any() for budget,counts in counts_by_budget.items()):raise ValueError('Moment design needs an even number per point')
    noise=random(cfg,seed,211).normal(0,sigma,(k,maximum//k))
    rows,audits,queries,costs,models,selections,designs=[],[],[],[],[],[],[]
    for mechanism,strength in cfg['mechanisms'].items():
        truth=legacy.residual_response(menu,strength);observations=truth[:,None]+noise
        queries+=query_records('moment',seed,mechanism,[f'menu:{i}:{j}' for i in range(k) for j in range(maximum//k)],observations.reshape(-1))
        true_g=z.T@(p*truth)
        for budget,counts in counts_by_budget.items():
            m=int(counts[0]);half=m//2
            all_z=np.repeat(z,m,axis=0);half_z=np.repeat(z,half,axis=0)
            all_y=observations[:,:m].reshape(-1);half_y=observations[:,:half].reshape(-1)
            full_ref=core.fit_gray(all_z[:,:3],all_y,sigma,cfg['gray_box'],True,cfg['area_penalty'])
            full_new=core.fit_gray(all_z,all_y,sigma,cfg['gray_box'],True,cfg['area_penalty'])
            half_ref=core.fit_gray(half_z[:,:3],half_y,sigma,cfg['gray_box'],True,cfg['area_penalty'])
            half_new=core.fit_gray(half_z,half_y,sigma,cfg['gray_box'],True,cfg['area_penalty'])
            cert=core.moment_certificate(z,p,observations[:,:m].mean(axis=1),counts,sigma,cfg['admission_alpha'])
            error=cert['mean']-true_g;statistic=float(error@cert['inverse']@error)
            contains=bool(statistic <= cert['critical_value']+1e-10)
            for method in cfg['moment']['methods']:
                old,new=(full_ref,full_new) if method=='uniform_all_fit' else (half_ref,half_new)
                theta0,theta=core.encode_gray4(old),core.encode_gray4(new);po,pn=z@theta0,z@theta
                if method=='split_frozen':
                    decision=core.frozen_contrast(pn,po,observations[:,half:m].mean(axis=1),counts//2,p,sigma,cfg['admission_alpha'],cfg['practical_mse_margin_kwh2'])
                    stage={'fit':[f'menu:{i}:{j}' for i in range(k) for j in range(half)],'independent_certificate':[f'menu:{i}:{j}' for i in range(k) for j in range(half,m)]}
                else:
                    decision=core.moment_upper(theta,theta0,cert,cfg['practical_mse_margin_kwh2'])
                    stage={'fit_and_joint_certificate':[f'menu:{i}:{j}' for i in range(k) for j in range(half if method=='uniform_half_fit' else m)]}
                    if method=='uniform_half_fit':stage['joint_certificate_only']=[f'menu:{i}:{j}' for i in range(k) for j in range(half,m)]
                meta={'suite':'moment','seed':seed,'mechanism':mechanism,'total_budget':budget,'cell':'fixed_source_menu','method':method,
                    'n_observed_pairs':budget,'n_physical_rollouts':2*budget,'n_target_labels':0,'menu_size':k,'certificate_scope':'finite_menu',
                    'fixed_dictionary':True,'fixed_design_before_labels':True,'uniform_over_coefficients':method!='split_frozen',
                    'fit_certificate_overlap_allowed':method!='split_frozen','moment_rank':cert['rank'],
                    'joint_moment_contains_truth':contains if method!='split_frozen' else None,
                    'joint_moment_statistic':statistic if method!='split_frozen' else None,'joint_moment_chi2_critical':cert['critical_value'] if method!='split_frozen' else None}
                rows.append({**meta,**menu_metrics(pn,po,truth,decision,cfg['practical_mse_margin_kwh2'])})
                costs+=core.cost_rows('moment',seed,mechanism,budget,method,stage)
                selections.append({**meta,'accepted':decision['accepted']})
                models.append({**meta,'reference':model_record(old),'candidate':model_record(new),'candidate_minus_reference':theta-theta0})
                audits.append({**meta,'estimated_mse_difference':decision['estimated_mse_difference'],'upper_mse_difference':decision['upper_mse_difference'],
                    'accepted':decision['accepted'],'dictionary_sha256':digest(z),'weights_sha256':digest(p),'counts_sha256':digest(counts)})
            designs.append({'suite':'moment','seed':seed,'mechanism':mechanism,'total_budget':budget,'counts':counts,
                'dictionary':z,'weights':p,'moment_covariance':cert['variance'],'moment_mean':cert['mean'],'target_truth_moment_for_audit_only':true_g,
                'rank':cert['rank'],'fixed_design':True,'oracle_truth_used_for_fitting_or_certificate':False})
    return rows,audits,queries,costs,models,selections,designs


def summarize(values):
    values=np.asarray(values,dtype=float);n=len(values);mean=float(values.mean());sd=float(values.std(ddof=1)) if n>1 else 0.
    h=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else float('nan')
    return {'n':n,'mean':mean,'std':sd,'t95_lower':mean-h,'t95_upper':mean+h}


def aggregate(frame):
    out=[];keys=['suite','mechanism','total_budget','cell','method']
    for identity,group in frame.groupby(keys,sort=True):
        metrics=DEPLOY_METRICS if identity[0]=='deployment' else MENU_METRICS
        if identity[0]=='moment' and identity[-1]!='split_frozen':metrics=metrics+['joint_moment_contains_truth']
        for metric in metrics:out.append(dict(zip(keys,identity))|{'metric':metric}|summarize(group[metric]))
    return pd.DataFrame(out)


def paired(frame,cfg):
    out=[];keys=['suite','mechanism','total_budget','cell']
    contrasts={'deployment':cfg['deployment_contrasts'],'replication':[['contrast','uniform']],
        'moment':[['uniform_all_fit','split_frozen'],['uniform_half_fit','split_frozen'],['uniform_all_fit','uniform_half_fit']]}
    for identity,group in frame.groupby(keys,sort=True):
        metrics=DEPLOY_METRICS if identity[0]=='deployment' else MENU_METRICS
        for method,control in contrasts[identity[0]]:
            a=group[group.method==method].set_index('seed');b=group[group.method==control].set_index('seed')
            if set(a.index)!=set(b.index):raise AssertionError('Unmatched seed pairing')
            for metric in metrics:
                delta=(a[metric].astype(float)-b[metric].astype(float)).sort_index().to_numpy();s=summarize(delta)
                out.append(dict(zip(keys,identity))|{'method':method,'control':control,'metric':metric,'mean_difference':s.pop('mean'),**s,
                    'wins':int((delta< -1e-12).sum()),'ties':int((abs(delta)<=1e-12).sum()),'losses':int((delta>1e-12).sum())})
    return pd.DataFrame(out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    cfg=json.loads((HERE/'protocol.json').read_text());lock=json.loads((HERE/'protocol_lock.json').read_text())
    if sha(HERE/'protocol.json')!=lock['protocol_sha256']:raise RuntimeError('Protocol hash mismatch')
    for filename,digest_ in lock['source_sha256'].items():
        if sha(HERE/filename)!=digest_:raise RuntimeError(f'Source hash mismatch: {filename}')
    if args.output.exists():raise FileExistsError('Use a fresh output directory')
    args.output.mkdir(parents=True)
    start={'started_utc':datetime.now(timezone.utc).isoformat(),'protocol':cfg,'lock':lock}
    (args.output/'RUN_START.json').write_text(json.dumps(start,indent=2))
    total_clock=time.perf_counter();timing=[]
    try:
        buffer=io.StringIO();tests=unittest.TextTestRunner(stream=buffer,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_invariants))
        (args.output/'invariant_tests.txt').write_text(buffer.getvalue())
        if not tests.wasSuccessful():raise RuntimeError('Pre-run invariants failed')
        accumulated=[[] for _ in range(7)]
        for seed in cfg['seeds']:
            for name,runner in [('deployment',deployment_seed),('replication',replication_seed),('moment',moment_seed)]:
                tick=time.perf_counter();values=runner(cfg,seed)
                timing.append({'seed':seed,'suite':name,'elapsed_seconds':time.perf_counter()-tick})
                for destination,source in zip(accumulated,values):destination.extend(source)
            print(f'Physical v4 seed {seed} completed',flush=True)
        rows,audits,queries,costs,models,selections,designs=accumulated
        frame=pd.DataFrame(rows);costframe=pd.DataFrame(costs);queryframe=pd.DataFrame(queries)
        dep=frame[frame.suite=='deployment']
        if dep.anchor_max_change_kwh.max()>1e-10:raise AssertionError('Hard anchor changed')
        if dep.true_operating_violation_rate.max()>0:raise AssertionError('Teacher outside feasible controls')
        protected=dep[dep.method.isin(['gray3_constrained','gray4_constrained'])]
        if protected[['operating_violation_rate','capacity_violation_rate','increment_violation_rate']].to_numpy().max()>0:raise AssertionError('Constrained gray model violated declared envelope')
        constraint_rows=pd.DataFrame([row for row in selections if row['suite']=='deployment' and row['method'] in ('gray3_constrained','gray4_constrained')])
        constraint_rows['constraint_active']=constraint_rows.constraint_min_slack<=1e-7
        outputs={'per_seed.csv':frame,'aggregate.csv':aggregate(frame),'paired.csv':paired(frame,cfg),
            'admission_audit.csv':pd.DataFrame(audits),'query_ledger.csv':queryframe,'observation_cost_ledger.csv':costframe,
            'selection_rows.csv':pd.DataFrame(selections),'constraint_audit.csv':constraint_rows}
        for suite in ('deployment','replication','moment'):outputs[f'{suite}_per_seed.csv']=frame[frame.suite==suite].dropna(axis=1,how='all')
        for name,data in outputs.items():data.to_csv(args.output/name,index=False)
        (args.output/'fitted_models.json').write_text(json.dumps(clean(models),indent=2))
        (args.output/'design_audit.json').write_text(json.dumps(clean(designs),indent=2))
        sa,_,ua,_,_=ref.anchor_system();anchor=ref.baseline(sa,ua)
        summary={'status':'completed','protocol_sha256':lock['protocol_sha256'],'tests_passed':tests.testsRun,
            'per_seed_rows':len(frame),'rows_by_suite':frame.suite.value_counts().to_dict(),'model_decisions':len(selections),
            'cost_ledger_rows':len(costframe),'observation_rollout_cost_per_pair':2,'anchor_max_change_kwh':float(dep.anchor_max_change_kwh.max()),
            'legacy_anchor_endpoint_kwh':float(anchor[-1,-1]),'legacy_anchor_operating_violations':int((anchor>9).sum()),
            'constrained_gray_test_envelope_violations':int((protected.increment_violation_rate>0).sum()),
            'constraint_activity':[{'method':key[0],'mechanism':key[1],'total_budget':int(key[2]),'active_fits':int(group.constraint_active.sum()),'fits':len(group)}
                for key,group in constraint_rows.groupby(['method','mechanism','total_budget'])],
            'no_regime_oracle_in_learner':True,'regime_ablation':'not run: no observed pre-prediction regime variable exists in archived setup; scoped API tested only',
            'post_test_tuning':False,'invalidated_completed_runs':[],
            'finite_menu_certificate_scope':'Fixed finite menu, fixed dictionary and design, known independent Gaussian pair noise. No automatic guarantee for a continuous target, adaptive replication, unknown noise or changed menu weights.',
            'deployment_admission_scope':'Single-candidate Student-t heuristic, independent admission labels; not a distribution-free theorem.',
            'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'threadpools':threadpool_info()}}
        (args.output/'summary.json').write_text(json.dumps(clean(summary),indent=2))
        (args.output/'timings.json').write_text(json.dumps({'started_utc':start['started_utc'],'finished_utc':datetime.now(timezone.utc).isoformat(),
            'total_elapsed_seconds':time.perf_counter()-total_clock,'per_seed_suite':timing},indent=2))
        hashes={path.name:sha(path) for path in sorted(args.output.iterdir()) if path.is_file()}
        (args.output/'artifact_hashes.json').write_text(json.dumps(hashes,indent=2))
        print(json.dumps({'status':'completed','tests_passed':tests.testsRun,'rows_by_suite':summary['rows_by_suite']}),flush=True)
    except Exception as exc:
        (args.output/'failure.json').write_text(json.dumps({'error':repr(exc),'traceback':traceback.format_exc()},indent=2))
        raise


if __name__=='__main__':main()
