"""Physical v5 reproducible experiment; fresh output only, never previews files."""
from __future__ import annotations
import os
for _k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[_k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import sys, argparse, hashlib, json, time, platform, io, unittest
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
import core
from core import ref,legacy

HERE=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x

def digest(x):return hashlib.sha256(json.dumps(clean(x),sort_keys=True).encode()).hexdigest()
def rng(cfg,seed,stream):return np.random.default_rng(np.random.SeedSequence([cfg['seed_entropy'],seed,stream]))
def model_record(m):return {'kind':m.kind,'coefficients':m.coefficients,'constrained':m.constrained,'min_slack':m.min_slack}

def summary(a):
    a=np.asarray(a,dtype=float);n=len(a);mean=float(a.mean());sd=float(a.std(ddof=1)) if n>1 else 0.
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
    return {'n':n,'mean':mean,'sd':sd,'ci_low':mean-half,'ci_high':mean+half}


def validate_lock():
    lock=json.loads((HERE/'protocol_lock.json').read_text())
    for rel,want in lock['files'].items():
        p=(HERE/rel).resolve()
        if sha(p)!=want:raise AssertionError(f'Source/protocol lock mismatch: {rel}')
    return lock


def build_models(cfg,bank,y,ns,gamma):
    sigma=cfg['pair_noise_std_kwh'];z=core.response(bank);x,a=legacy.response_basis(bank,ns)
    models={'frozen_base':core.Model('old',np.zeros(ns.shape[1])),
            'old_all_fit':core.fit_old(x,y,sigma),
            'old_area_all_fit':core.fit_area(x,a,y,sigma,gamma,cfg['area_penalty'])}
    for kind in core.COLUMNS:
        models[kind+'_constrained']=core.fit_gray(z,y,sigma,kind,cfg['gray_box'],True,cfg['area_penalty'],cfg['cd_penalty'])
    for kind in ['gray4','gray7']:
        models[kind+'_unconstrained']=core.fit_gray(z,y,sigma,kind,cfg['gray_box'],False,cfg['area_penalty'],cfg['cd_penalty'])
    if set(models)!=set(cfg['structure_methods']):raise AssertionError('Method registry differs')
    return models


def run_seed(cfg,seed):
    sigma=cfg['pair_noise_std_kwh'];box=cfg['gray_box'];ns=ref.anchor_system()[-1]
    bank=ref.make_bank(rng(cfg,seed,10),cfg['fit_bank_pairs'])
    design=ref.make_bank(rng(cfg,seed,11),cfg['unlabeled_design_pairs'])
    xd,ad=legacy.response_basis(design,ns);gamma,orth=legacy.residualize(xd,ad)
    fit_noise=rng(cfg,seed,14).normal(0,sigma,len(bank.s0))
    menu=ref.make_bank(rng(cfg,seed,20),cfg['certificate_menu_size']);k=len(menu.s0);w=np.full(k,1/k)
    rows=[];cert_rows=[];menu_audit=[];models_log=[];costs=[];queries=[];pending=[];plans=[];diagnostics=[]
    # Source model fits and every replication count are fixed before menu observations.
    for mechanism,strength in cfg['mechanisms'].items():
        y=legacy.residual_response(bank,strength)+fit_noise
        queries += [{'seed':seed,'mechanism':mechanism,'observation_id':f'fit:{i}','observed_residual_kwh':float(v)} for i,v in enumerate(y)]
        for budget in cfg['total_budgets']:
            fullbank=legacy.subset(bank,np.arange(budget));fitted=build_models(cfg,fullbank,y[:budget],ns,gamma)
            for name,m in fitted.items():
                nobs=0 if name=='frozen_base' else budget
                meta={'suite':'structure','seed':seed,'mechanism':mechanism,'strength':strength,'total_budget':budget,'method':name,
                  'n_observed_pairs':nobs,'n_physical_rollouts':2*nobs,'n_fit_pairs':nobs,'n_certificate_pairs':0,'n_target_labels':0,
                  'constrained':m.constrained,'constraint_min_slack':m.min_slack,'accepted':None}
                pending.append((meta,m));models_log.append({**meta,**model_record(m)})
                if nobs:costs+=core.cost_rows(seed,mechanism,budget,name,{'fit':[f'fit:{i}' for i in range(budget)]},'structure')
            nf=budget//2;nc=budget-nf;split=legacy.subset(bank,np.arange(nf));z=core.response(split)
            reference=core.fit_gray(z,y[:nf],sigma,'gray4',box,True,cfg['area_penalty'],cfg['cd_penalty'])
            candidates=[core.fit_gray(z,y[:nf],sigma,kind,box,True,cfg['area_penalty'],cfg['cd_penalty']) for kind in ['gray6_soc','gray7']]
            po=core.predict(reference,menu,ns);pp=[core.predict(m,menu,ns) for m in candidates]
            directions=np.column_stack([p-po for p in pp])
            base_meta={'suite':'certificate_deployment','seed':seed,'mechanism':mechanism,'strength':strength,'total_budget':budget,
              'n_observed_pairs':budget,'n_physical_rollouts':2*budget,'n_fit_pairs':nf,'n_certificate_pairs':nc,'n_target_labels':0,
              'constrained':True,'accepted':None}
            # These unchecked split controls use only nf observations. Unused budget is explicit.
            for name,m in [('split_gray4_reference',reference),('split_gray7_unchecked',candidates[1]),('allfit_gray7',fitted['gray7_constrained'])]:
                used=budget if name=='allfit_gray7' else nf
                meta={**base_meta,'method':name,'n_observed_pairs':used,'n_physical_rollouts':2*used,'n_fit_pairs':used,'n_certificate_pairs':0,
                      'unused_pair_budget':budget-used,'constraint_min_slack':m.min_slack}
                pending.append((meta,m));models_log.append({**meta,**model_record(m)})
                costs+=core.cost_rows(seed,mechanism,used,name,{'fit':[f'fit:{i}' for i in range(used)]},'certificate_deployment_control')
                for row in costs[-used:]:row['total_budget']=budget;row['n_observed_pairs']=used
            for method in cfg['certificate_methods']:
                is_scalar=method.startswith('frozen');is_two=method.startswith('direction2')
                d=directions if is_two else directions[:,1:2]
                allocation='contrast' if method.endswith('contrast') else 'trace' if method.endswith('trace') else 'uniform'
                counts=core.allocate(w,d,sigma,nc,allocation)
                plans.append({'meta':{**base_meta,'method':method,'unused_pair_budget':0},'reference':reference,'candidates':candidates,
                  'po':po,'directions':d,'counts':counts,'is_scalar':is_scalar,'is_two':is_two,'allocation':allocation,
                  'frozen_hash':digest({'reference':model_record(reference),'candidates':[model_record(m) for m in candidates]}),
                  'menu_design_hash':digest({'s0':menu.s0,'temperature':menu.temperature,'u0':menu.u0,'u1':menu.u1,'weights':w,'counts':counts})})
    # Independent Gaussian noise table is shared across methods; each uses its own charged prefix.
    max_reps=max(int(p['counts'].max()) for p in plans)
    noise=rng(cfg,seed,21).normal(0,sigma,(k,max_reps))
    menu_truths={m:legacy.residual_response(menu,s) for m,s in cfg['mechanisms'].items()}
    for mechanism,truth in menu_truths.items():
        obs=truth[:,None]+noise
        queries += [{'seed':seed,'mechanism':mechanism,'observation_id':f'menu:{i}:{j}','observed_residual_kwh':float(obs[i,j])} for i in range(k) for j in range(max_reps)]
    for plan in plans:
        meta=plan['meta'];mechanism=meta['mechanism'];truth=menu_truths[mechanism];counts=plan['counts'];po=plan['po'];d=plan['directions']
        means=truth+np.array([noise[i,:count].mean() for i,count in enumerate(counts)])
        moment=None;contains=None;stat=None
        if plan['is_scalar']:
            lam=np.array([1.]);decision=core.scalar_bound(po+d[:,0],po,means,counts,w,sigma,cfg['certificate_alpha'],cfg['practical_mse_margin_kwh2'])
            deployed=lam if decision['accepted'] else np.zeros(1)
        else:
            moment=core.direction_moments(d,po,means,counts,w,sigma,cfg['certificate_alpha'])
            decision=core.choose_direction(moment,cfg['practical_mse_margin_kwh2'],cfg['direction2_grid_denominator'])
            lam=decision.pop('weights');deployed=decision.pop('deployed_weights')
            true_g=d.T@(w*(truth-po));error=moment['mean']-true_g
            stat=float(error@moment['inverse']@error);contains=bool(stat<=moment['chi2']+1e-10)
        candidate_prediction=po+d@lam;deployment_prediction=po+d@deployed
        true_delta=float(w@((candidate_prediction-truth)**2-(po-truth)**2))
        true_deployed_delta=float(w@((deployment_prediction-truth)**2-(po-truth)**2))
        full_lam=lam if plan['is_two'] else np.r_[0.,lam]
        full_deployed=deployed if plan['is_two'] else np.r_[0.,deployed]
        selected=core.mix_models(plan['reference'],plan['candidates'],full_deployed,box)
        frozen_menu_meta={'suite':'certificate','seed':seed,'mechanism':mechanism,'strength':meta['strength'],'total_budget':meta['total_budget'],
          'cell':'fixed_source_menu','method':meta['method'],'n_observed_pairs':meta['n_observed_pairs'],'n_physical_rollouts':meta['n_physical_rollouts'],
          'n_fit_pairs':meta['n_fit_pairs'],'n_certificate_pairs':meta['n_certificate_pairs'],'n_target_labels':0,'allocation':plan['allocation'],
          'certificate_scope':'conditional_fixed_finite_source_menu','frozen_models_sha256':plan['frozen_hash'],'menu_design_sha256':plan['menu_design_hash']}
        cert_rows.append({**frozen_menu_meta,**decision,'lambda_soc':float(full_lam[0]),'lambda_full':float(full_lam[1]),
          'deployed_lambda_soc':float(full_deployed[0]),'deployed_lambda_full':float(full_deployed[1]),
          'candidate_mse_kwh2':float(w@(candidate_prediction-truth)**2),'reference_mse_kwh2':float(w@(po-truth)**2),
          'deployed_mse_kwh2':float(w@(deployment_prediction-truth)**2),'true_candidate_mse_difference':true_delta,
          'true_deployed_mse_difference':true_deployed_delta,'upper_covers_selected_difference':bool(decision['upper']>=true_delta-1e-12),
          'harmful_adoption':bool(decision['accepted'] and true_delta>0),'margin_failure_adoption':bool(decision['accepted'] and true_delta>=-cfg['practical_mse_margin_kwh2']),
          'joint_moment_contains_truth':contains,'joint_moment_statistic':stat,
          'joint_chi2_critical':moment['chi2'] if moment else None})
        for i,count in enumerate(counts):
            menu_audit.append({**frozen_menu_meta,'menu_index':i,'replications':int(count),'weight':w[i],'d_soc':float(plan['directions'][i,0]) if plan['is_two'] else None,
              'd_full':float(plan['directions'][i,-1]),'observed_mean':float(means[i]),'fixed_before_menu_outcomes':True})
        selected_meta={**meta,'accepted':decision['accepted'],'constraint_min_slack':selected.min_slack}
        pending.append((selected_meta,selected));models_log.append({**selected_meta,**model_record(selected),'deployed_direction_weights':full_deployed})
        stages={'fit':[f'fit:{i}' for i in range(meta['n_fit_pairs'])],
          'independent_certificate':[f'menu:{i}:{j}' for i,count in enumerate(counts) for j in range(count)]}
        costs+=core.cost_rows(seed,mechanism,meta['total_budget'],meta['method'],stages,'certificate_deployment')
    # Untouched continuous-distribution test bank is created after all decisions.
    test=ref.make_bank(rng(cfg,seed,30),cfg['test_pairs_per_cell'])
    for cell,(b,degraded) in legacy.factorial_banks(test).items():
        core.validate_box(b,box)
        for meta,m in pending:rows.append({**meta,'cell':cell,**core.evaluate(m,b,meta['strength'],degraded,ns)})
    # Oracle diagnostics are generated after all decisions and never used by learners.
    diag_bank=ref.make_bank(rng(cfg,seed,40),cfg['unlabeled_design_pairs']);dz=core.response(diag_bank)
    dx,da=legacy.response_basis(diag_bank,ns)
    dictionaries={kind:dz[:,ix] for kind,ix in core.COLUMNS.items()}
    dictionaries.update(old=dx,old_area=np.column_stack([dx,da]))
    for mechanism,strength in cfg['mechanisms'].items():
        target=legacy.residual_response(diag_bank,strength)
        for kind,z in dictionaries.items():
            beta=np.linalg.lstsq(z,target,rcond=1e-12)[0];residual=z@beta-target
            diagnostics.append({'seed':seed,'mechanism':mechanism,'diagnostic':'noiseless_in_bank_projection','dictionary':kind,
              'rank':int(np.linalg.matrix_rank(z)),'columns':z.shape[1],'oracle_mse_floor':float(np.mean(residual**2)),
              'oracle_mae_floor':float(np.mean(abs(residual))),'n_diagnostic_pairs':len(target),'used_by_learner':False})
    audit={'seed':seed,'fit_pairs':len(bank.s0),'all_structure_methods_share_inputs_and_noise':True,
      'menu_independent_of_fit':True,'menu_counts_fixed_before_menu_labels':True,'test_after_all_decisions':True,
      'old_area_residualization':orth,'fit_bank_sha256':digest({'s0':bank.s0,'T':bank.temperature,'u0':bank.u0,'u1':bank.u1}),
      'maximum_menu_repetitions_generated':max_reps}
    return rows,cert_rows,menu_audit,models_log,costs,queries,diagnostics,audit


def aggregate(deployment,certificate):
    out=[];paired=[]
    metrics=['response_mae_kwh','response_mse_kwh2','trajectory_mae_kwh','operating_violation_rate','capacity_violation_rate','increment_violation_rate','anchor_max_change_kwh']
    for keys,g in deployment.groupby(['suite','mechanism','total_budget','cell','method'],sort=True):
        for metric in metrics:out.append(dict(zip(['suite','mechanism','total_budget','cell','method'],keys),metric=metric,**summary(g[metric])))
    for keys,g in certificate.groupby(['mechanism','total_budget','method'],sort=True):
        for metric in ['deployed_mse_kwh2','reference_mse_kwh2','true_deployed_mse_difference','accepted','radius','standard_error','harmful_adoption','upper_covers_selected_difference']:
            out.append({'suite':'certificate','mechanism':keys[0],'total_budget':keys[1],'cell':'fixed_source_menu','method':keys[2],'metric':metric,**summary(g[metric])})
    pairs={'structure':[('gray7_constrained','gray4_constrained'),('gray6_soc_constrained','gray4_constrained'),('gray5_cd_constrained','gray4_constrained'),
                        ('gray7_constrained','gray6_soc_constrained'),('gray7_constrained','old_area_all_fit'),('gray7_constrained','gray7_unconstrained'),('gray4_constrained','gray4_unconstrained')],
           'certificate_deployment':[(x,'allfit_gray7') for x in ['frozen_gray7_uniform','frozen_gray7_contrast','direction1_uniform','direction2_uniform','direction2_trace']]
                                    +[(x,'split_gray4_reference') for x in ['frozen_gray7_uniform','direction1_uniform','direction2_uniform','direction2_trace']]}
    for (suite,mech,budget,cell),g in deployment.groupby(['suite','mechanism','total_budget','cell'],sort=True):
        for a,b in pairs[suite]:
            for metric in metrics[:3]:
                aa=g[g.method==a].set_index('seed')[metric];bb=g[g.method==b].set_index('seed')[metric]
                diff=aa-bb
                paired.append({'suite':suite,'mechanism':mech,'total_budget':budget,'cell':cell,'candidate':a,'reference':b,'metric':metric,
                   'candidate_mean':float(aa.mean()),'reference_mean':float(bb.mean()),'relative_change_percent':float(100*(aa.mean()/bb.mean()-1)) if bb.mean()!=0 else None,
                   'wins':int((diff<0).sum()),'losses':int((diff>0).sum()),**summary(diff)})
    for (mech,budget),g in certificate.groupby(['mechanism','total_budget'],sort=True):
        for a,b in [('frozen_gray7_contrast','frozen_gray7_uniform'),('direction2_trace','direction2_uniform'),('direction1_uniform','frozen_gray7_uniform'),('direction2_uniform','direction1_uniform')]:
            for metric in ['deployed_mse_kwh2','radius','standard_error','accepted']:
                aa=g[g.method==a].set_index('seed')[metric].astype(float);bb=g[g.method==b].set_index('seed')[metric].astype(float);diff=aa-bb
                paired.append({'suite':'certificate','mechanism':mech,'total_budget':budget,'cell':'fixed_source_menu','candidate':a,'reference':b,'metric':metric,
                   'candidate_mean':float(aa.mean()),'reference_mean':float(bb.mean()),'relative_change_percent':float(100*(aa.mean()/bb.mean()-1)) if bb.mean()!=0 else None,
                   'wins':int((diff<0).sum()),'losses':int((diff>0).sum()),**summary(diff)})
    return pd.DataFrame(out),pd.DataFrame(paired)


def anchor_audit(cfg):
    s,temp,u,_,ns=ref.anchor_system();baseline=ref.baseline(s,u);records=[]
    for mechanism,strength in cfg['mechanisms'].items():
        for degraded in [False,True]:
            truth=legacy.teacher(s,temp,u,strength,degraded)
            for i,power in enumerate((.2,.5,.8)):
                for step in range(ref.H):records.append({'mechanism':mechanism,'degraded':degraded,'power_kw':power,'step':step+1,
                  'fixed_baseline_kwh':baseline[i,step],'true_teacher_kwh':truth[i,step],
                  'immutable_absolute_error_kwh':abs(baseline[i,step]-truth[i,step]),
                  'legacy_anchor_outside_operating_band':bool(baseline[i,step]<1 or baseline[i,step]>9),
                  'new_basis_max_absolute':float(abs(core.basis(s,temp,u)[i,step]).max())})
    return pd.DataFrame(records)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True,type=Path);ap.add_argument('--debug',action='store_true');args=ap.parse_args()
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=False);start=time.perf_counter()
    cfg=json.loads((HERE/'protocol.json').read_text());lock=validate_lock()
    if args.debug:cfg['seeds']=cfg['debug_seeds']
    (output/'RUN_START.json').write_text(json.dumps({'started_utc':datetime.now(timezone.utc).isoformat(),'debug':args.debug,'protocol_lock_sha256':sha(HERE/'protocol_lock.json')},indent=2)+'\n')
    (output/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    import test_invariants
    log=io.StringIO();res=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_invariants))
    (output/'invariant_tests.txt').write_text(log.getvalue())
    if not res.wasSuccessful():raise RuntimeError('Invariant tests failed')
    all_rows=[];cert=[];audit=[];models=[];costs=[];queries=[];diagnostics=[];design=[]
    for seed in cfg['seeds']:
        r=run_seed(cfg,seed)
        for target,part in zip([all_rows,cert,audit,models,costs,queries,diagnostics],r[:7]):target.extend(part)
        design.append(r[7]);print(f'Physical v5 seed {seed} completed',flush=True)
    deployment=pd.DataFrame(all_rows);certificate=pd.DataFrame(cert);agg,pair=aggregate(deployment,certificate)
    tables={'per_seed.csv':deployment,'certificate_per_seed.csv':certificate,'menu_audit.csv':pd.DataFrame(audit),
      'observation_cost_ledger.csv':pd.DataFrame(costs),'query_ledger.csv':pd.DataFrame(queries),
      'structural_diagnostics.csv':pd.DataFrame(diagnostics),'aggregate.csv':agg,'paired.csv':pair,'anchor_audit.csv':anchor_audit(cfg)}
    for name,df in tables.items():df.to_csv(output/name,index=False,float_format='%.17g',lineterminator='\n')
    (output/'fitted_models.json').write_text(json.dumps(clean(models),indent=2)+'\n')
    (output/'design_audit.json').write_text(json.dumps(clean(design),indent=2)+'\n')
    stats={'status':'passed','debug':args.debug,'tests_run':res.testsRun,'seeds':cfg['seeds'],'deployment_rows':len(deployment),
      'certificate_rows':len(certificate),'cost_ledger_rows':len(costs),'max_anchor_change_kwh':float(deployment.anchor_max_change_kwh.max()),
      'constrained_max_increment_violation':float(deployment[deployment.constrained].increment_violation_rate.max()),
      'constrained_max_operating_violation':float(deployment[deployment.constrained].operating_violation_rate.max()),
      'observed_harmful_finite_menu_adoptions':int(certificate.harmful_adoption.sum()),'observed_adoptions':int(certificate.accepted.sum()),
      'certificate_scope':'fixed finite source menu, conditional on independent fits, fixed replication design, known independent Gaussian pair noise; no transported population guarantee',
      'elapsed_seconds':time.perf_counter()-start,'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,
      'csv_sha256':{name:sha(output/name) for name in sorted(tables)}}
    (output/'summary.json').write_text(json.dumps(clean(stats),indent=2)+'\n')
    print(json.dumps(stats,indent=2),flush=True)


if __name__=='__main__':main()
