"""Frozen PhysicalTwin v9 experiment. All audit plans precede audit outcomes."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
from pathlib import Path
import hashlib, json, time, platform
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t, binomtest
import core
from core import ref, legacy, v5

HERE=Path(__file__).resolve().parent
GRAIN=['seed','mechanism','cell','method']


def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(clean(x),sort_keys=True).encode()).hexdigest()
def rng(cfg,seed,stream): return np.random.default_rng(np.random.SeedSequence([cfg['seed_entropy'],seed,stream]))
def bank_record(b): return {f:getattr(b,f) for f in ('s0','temperature','u0','u1')}
def versions(): return {'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__}


def validate_lock():
    lock=json.loads((HERE/'protocol_lock.json').read_text())
    for rel,expected in lock['files'].items():
        if sha(HERE/rel)!=expected: raise AssertionError('Locked source changed: '+rel)
    if versions()!=lock['runtime_versions']: raise AssertionError('Runtime changed')
    return lock


def metadata(seed,mechanism,cell,method,source_fit,target_fit,target_audit,menu_size):
    used=source_fit+target_fit+target_audit
    if used>144 or target_fit+target_audit>72: raise AssertionError('Budget exceeded')
    return dict(seed=seed,mechanism=mechanism,cell=cell,method=method,
                n_source_fit_pairs=source_fit,n_target_fit_pairs=target_fit,
                n_target_audit_pairs=target_audit,n_observed_pairs=used,
                n_physical_rollouts=2*used,unused_pair_budget=144-used,
                menu_size=menu_size,diagnostic_unused_source=method in ('common_k1_uniform','common_k2_uniform','common_k2_joint'))


def fit_gray(cfg,b,y):
    return core.fit_models(b,y,cfg['pair_noise_std_kwh'],cfg['gray_box'],cfg['area_penalty'],cfg['cd_penalty'])


def run_seed(cfg,seed,phase):
    sigma=cfg['pair_noise_std_kwh'];box=cfg['gray_box'];ns=ref.anchor_system()[-1]
    source=ref.make_bank(rng(cfg,seed,10),72)
    target=ref.make_bank(rng(cfg,seed,20),72)
    # Independent 12-point blocks; nested arms share their first points.
    audit=core.concatenate_banks(*(ref.make_bank(rng(cfg,seed,s),12) for s in (30,32,33)))
    target_banks=legacy.factorial_banks(target);audit_banks=legacy.factorial_banks(audit)
    source_noise=rng(cfg,seed,14).normal(0,sigma,72)
    target_noise=rng(cfg,seed,21).normal(0,sigma,72)
    frozen=core.frozen_physics(box)
    planned=[];pending=[];models=[];provenance=[];bank_hashes=[];queries=[]
    for name,b in [('source',source),('target',target),('audit36_nested',audit)]:
        bank_hashes.append(dict(seed=seed,data_id=name,sha256=digest(bank_record(b))))

    def add_model(meta,model):
        pending.append((meta,model))
        models.append({**meta,'kind':model.kind,'coefficients':model.coefficients,
                       'constrained':model.constrained,'minimum_slack':model.min_slack})

    # PHASE 1. Fit candidates and freeze every plan without audit outcomes.
    for mi,(mechanism,strength) in enumerate(cfg['mechanisms'].items()):
        sy=legacy.residual_response(source,strength)+source_noise
        for i,value in enumerate(sy):
            queries.append(dict(seed=seed,mechanism=mechanism,cell='shared_source',data_id='source_fit',
                                point_index=i,replication=0,observed_response=value))
        for ci,cell in enumerate(cfg['cells']):
            tb,degraded=target_banks[cell]
            ty=legacy.residual_response(tb,strength,degraded)+target_noise
            t36bank=legacy.subset(tb,np.arange(36))
            t36=fit_gray(cfg,t36bank,ty[:36]);t72=fit_gray(cfg,tb,ty)
            pooled=fit_gray(cfg,core.concatenate_banks(source,t36bank),np.r_[sy,ty[:36]])
            controls=[('frozen_base',frozen,0,0),('target36_unchecked',t36['gray7'],0,36),
                      ('target72_unchecked',t72['gray7'],0,72)]
            for name,m,nsource,ntarget in controls:
                add_model(metadata(seed,mechanism,cell,name,nsource,ntarget,0,12),m)
            candidates=[t36['gray7'],t36['gray4'],pooled['gray7'],pooled['gray4']]
            names=['target36_gray7','target36_gray4','pooled72_36_gray7','pooled72_36_gray4']
            if phase=='base':
                arms=[('target36_contrast',1,12,'adaptive','bonferroni',0),
                      ('target36_uniform',1,12,'uniform','bonferroni',0),
                      ('common_k1_uniform',1,12,'uniform','bonferroni',72),
                      ('common_k2_uniform',2,12,'uniform','bonferroni',72),
                      ('common_k4_uniform',4,12,'uniform','bonferroni',72),
                      ('common_k2_joint',2,12,'uniform','joint_gaussian',72),
                      ('common_k4_joint',4,12,'uniform','joint_gaussian',72),
                      ('family4_legacy',4,12,'adaptive','bonferroni',72),
                      ('family4_joint',4,12,'adaptive','joint_gaussian',72),
                      ('target36_menu18',1,18,'uniform','bonferroni',0),
                      ('target36_menu36',1,36,'uniform','bonferroni',0)]
            else:
                arms=[('target36_contrast',1,12,'adaptive','bonferroni',0),
                      ('common_k4_joint',4,12,'uniform','joint_gaussian',72),
                      ('family4_joint',4,12,'adaptive','joint_gaussian',72),
                      ('family4_joint_allocation',4,12,'joint_proposal','joint_gaussian',72)]
            for ai,(name,k,m,allocation,certificate,nsource) in enumerate(arms):
                menu=legacy.subset(audit_banks[cell][0],np.arange(m))
                v5.validate_box(menu,box)
                w=np.full(m,1/m)
                rp=v5.predict(frozen,menu,ns)
                order=[3,2,1,0] if name.startswith('family4_') else list(range(k))
                selected_candidates=[candidates[j] for j in order]
                selected_names=[names[j] for j in order]
                pred=np.column_stack([v5.predict(x,menu,ns) for x in selected_candidates])
                stream=10000+mi*1000+ci*100+ai*2
                plan=core.make_plan(rp,pred,selected_names,w,sigma,36,cfg['certificate_alpha'],
                    allocation,certificate,rng(cfg,seed,stream),cfg['quantile_simulations'],
                    cfg['quantile_failure_probability'],rng(cfg,seed,stream+1))
                p=plan.base
                ph=digest(dict(reference=p.reference,directions=p.directions,weights=p.weights,
                    counts=p.counts,names=p.candidate_names,critical=plan.critical,
                    certificate=certificate,allocation=plan.allocation_selected))
                meta=metadata(seed,mechanism,cell,name,nsource,36,36,m)
                planned.append((meta,frozen,selected_candidates,plan,ph))
                provenance.append({**meta,'plan_sha256':ph,'menu_sha256':digest(bank_record(menu)),
                    'fit36_sha256':digest(t36['gray7'].coefficients),
                    'candidate_predictions_sha256':digest(pred),'allocation_sha256':digest(p.counts),
                    'planned_before_audit_outcomes':True,'fit_audit_disjoint':True,
                    'allocation_selected':plan.allocation_selected,'planning_objective':plan.planning_objective,
                    'menu_distribution':'v4 feasible-control simulator; nested independent 12-point blocks',
                    'population_certificate':False})
            for role,y in [('target_fit',ty)]:
                for i,value in enumerate(y):
                    queries.append(dict(seed=seed,mechanism=mechanism,cell=cell,data_id=role,
                                        point_index=i,replication=0,observed_response=value))

    # PHASE 2. Generate independent audit noise only after all plans exist.
    audit_noise=rng(cfg,seed,31).normal(0,sigma,(36,36))
    truth_banks={(mechanism,cell):legacy.residual_response(audit_banks[cell][0],strength,
                 audit_banks[cell][1]) for mechanism,strength in cfg['mechanisms'].items() for cell in cfg['cells']}
    certs=[];candidate_rows=[];menu_rows=[]
    for meta,reference,candidates,plan,ph in planned:
        p=plan.base;m=meta['menu_size'];truth=truth_banks[(meta['mechanism'],meta['cell'])][:m]
        noise_means=np.array([audit_noise[i,:n].mean() for i,n in enumerate(p.counts)])
        means=truth+noise_means
        dec=core.decide(plan,means,cfg['practical_mse_margin_kwh2'])
        true_g=p.directions.T@(p.weights*(truth-p.reference))
        events=dec['moment']-true_g <= plan.critical*np.sqrt(dec['variance'])+1e-12
        j=dec['selected_index'];lam=dec['deployed_lambda']
        deployed_pred=p.reference+lam*p.directions[:,j]
        reference_mse=float(p.weights@(p.reference-truth)**2)
        deployed_mse=float(p.weights@(deployed_pred-truth)**2)
        cov=plan.covariance
        sd=np.sqrt(np.diag(cov));corr=np.divide(cov,sd[:,None]*sd[None,:],out=np.zeros_like(cov),where=(sd[:,None]*sd[None,:])>0)
        certs.append({**meta,'certificate':plan.kind,'alpha_total':p.alpha_family,
            'alpha_statistical':plan.alpha_statistical,'alpha_numerical':plan.alpha_numerical,
            'quantile_simulations':plan.simulations,'quantile_order_index':plan.order_index_1based,
            'quantile_failure_bound':plan.numerical_tail_bound,'critical':plan.critical,
            'family_size':len(p.candidate_names),'allocation':plan.allocation_selected,
            'plan_sha256':ph,'selected_candidate':dec['selected_name'],'accepted':dec['accepted'],
            'deployed_lambda':lam,'selected_upper':dec['upper'][j],
            'family_confidence_event_contains_truth':bool(events.all()),
            'deployed_menu_mse_kwh2':deployed_mse,'reference_menu_mse_kwh2':reference_mse,
            'harmful_adoption':bool(dec['accepted'] and deployed_mse>reference_mse+1e-12),
            'margin_failure_adoption':bool(dec['accepted'] and deployed_mse-reference_mse>=-cfg['practical_mse_margin_kwh2']),
            'covariance_json':json.dumps(cov.tolist()),'correlation_json':json.dumps(corr.tolist()),
            'mean_pair_correlation':float(corr[np.triu_indices(len(corr),1)].mean()) if len(corr)>1 else 1.,
            'certificate_scope':'conditional_sampled_menu_MSE_known_gaussian'})
        for k,name in enumerate(p.candidate_names):
            candidate_pred=p.reference+dec['candidate_lambda'][k]*p.directions[:,k]
            diff=float(p.weights@(candidate_pred-truth)**2)-reference_mse
            candidate_rows.append({**meta,'candidate':name,'selected':k==j,
                'moment':dec['moment'][k],'true_moment':true_g[k],'variance':dec['variance'][k],
                'second':dec['second'][k],'lambda':dec['candidate_lambda'][k],
                'upper':dec['upper'][k],'true_menu_difference':diff,
                'event_holds':bool(events[k]),'bound_covers':bool(dec['upper'][k]>=diff-1e-12)})
        for i,n in enumerate(p.counts):
            menu_rows.append({**meta,'point_index':i,'replications':int(n),'weight':p.weights[i],
                'observed_mean':means[i],'reference_prediction':p.reference[i],
                'directions_json':json.dumps(p.directions[i].tolist()),'plan_sha256':ph})
        model=core.deploy(reference,candidates,dec,box)
        add_model({**meta,'accepted':dec['accepted'],'deployed_lambda':lam,'selected_candidate':dec['selected_name']},model)
    for (mechanism,cell),truth in truth_banks.items():
        relevant=[p.base.counts for meta,_,_,p,_ in planned if meta['mechanism']==mechanism and meta['cell']==cell]
        for i in range(36):
            max_n=max([int(n[i]) for n in relevant if len(n)>i] or [0])
            for j in range(max_n):
                queries.append(dict(seed=seed,mechanism=mechanism,cell=cell,data_id='audit',point_index=i,
                                    replication=j,observed_response=truth[i]+audit_noise[i,j]))

    # PHASE 3. Evaluation is generated after all deployment decisions.
    test=ref.make_bank(rng(cfg,seed,40),cfg['test_pairs_per_cell'])
    test_banks=legacy.factorial_banks(test)
    bank_hashes.append(dict(seed=seed,data_id='independent_test',sha256=digest(bank_record(test))))
    rows=[];menus=[];costs=[]
    for meta,model in pending:
        mechanism,cell=meta['mechanism'],meta['cell']
        b,degraded=test_banks[cell]
        metrics=v5.evaluate(model,b,cfg['mechanisms'][mechanism],degraded,ns)
        fm=v5.evaluate(frozen,b,cfg['mechanisms'][mechanism],degraded,ns)
        rows.append({**meta,**metrics,'constrained':model.constrained,'constraint_min_slack':model.min_slack,
            'delta_frozen_mse_kwh2':metrics['response_mse_kwh2']-fm['response_mse_kwh2'],
            'delta_frozen_mae_kwh':metrics['response_mae_kwh']-fm['response_mae_kwh']})
        m=meta['menu_size'];menu=legacy.subset(audit_banks[cell][0],np.arange(m))
        truth=truth_banks[(mechanism,cell)][:m]
        pred=v5.predict(model,menu,ns);rp=v5.predict(frozen,menu,ns)
        menus.append({**meta,'menu_mse_kwh2':float(np.mean((pred-truth)**2)),
            'menu_mae_kwh':float(np.mean(abs(pred-truth))),
            'delta_frozen_mse_kwh2':float(np.mean((pred-truth)**2-(rp-truth)**2)),
            'delta_frozen_mae_kwh':float(np.mean(abs(pred-truth)-abs(rp-truth)))})
        for stage,field in [('source_fit','n_source_fit_pairs'),('target_fit','n_target_fit_pairs'),('target_audit','n_target_audit_pairs')]:
            costs.append({**meta,'stage':stage,'stage_pairs':meta[field]})
    return dict(per_seed=rows,finite_menu_per_seed=menus,certificate_per_seed=certs,
                candidate_certificates=candidate_rows,menu_audit=menu_rows,
                observation_costs=costs,data_split_audit=provenance,bank_hashes=bank_hashes,
                query_ledger=queries),models


def paired(a,b,family_size):
    if not a.index.equals(b.index): raise AssertionError('Pairing mismatch')
    delta=(a-b).to_numpy();n=len(delta);mean=float(delta.mean())
    sd=float(delta.std(ddof=1)) if n>1 else np.nan
    if n>1 and sd>0:
        se=sd/np.sqrt(n);half=t.ppf(.975,n-1)*se
        simultaneous=t.ppf(1-.05/(2*family_size),n-1)*se
        p=float(2*t.sf(abs(mean)/se,n-1))
    elif n>1: half=simultaneous=0.;p=1. if mean==0 else 0.
    else: half=simultaneous=p=np.nan
    wins=int(np.sum(delta < -1e-12));losses=int(np.sum(delta>1e-12))
    return dict(n_seeds=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),
        mean_difference=mean,sd_difference=sd,ci95_low=mean-half,ci95_high=mean+half,
        ci95_bonferroni_low=mean-simultaneous,ci95_bonferroni_high=mean+simultaneous,
        p_t=p,p_sign=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.,
        wins=wins,losses=losses,ties=n-wins-losses,
        relative_change_percent=100*(a.mean()/b.mean()-1) if b.mean() else np.nan)


def summarize(cfg,tables,phase):
    d=tables['per_seed'];metric=cfg['primary_performance_metric']
    macro=d.groupby(['seed','method'],as_index=False).agg(response_mae_kwh=('response_mae_kwh','mean'),
        response_mse_kwh2=('response_mse_kwh2','mean'),mean_observed_pairs=('n_observed_pairs','mean'),n_cells=('cell','size'))
    if not macro.n_cells.eq(12).all(): raise AssertionError('Unbalanced macro cells')
    contrasts=cfg['primary_contrasts'] if phase=='base' else cfg['joint_primary_contrasts']
    rows=[]
    for item in contrasts:
        a=macro[macro.method==item['candidate']].set_index('seed')[metric].sort_index()
        b=macro[macro.method==item['reference']].set_index('seed')[metric].sort_index()
        z=paired(a,b,len(contrasts))
        rows.append({**item,**z,'metric':metric,'family_size':len(contrasts),
            'practical_mean_improvement':z['relative_change_percent']<=-1,
            'simultaneous_interval_supports_one_percent':z['ci95_bonferroni_high']<-.01*z['reference_mean']})
    primary=pd.DataFrame(rows)
    for col in ('p_t','p_sign'):
        pv=primary[col].to_numpy();adjusted=np.full(len(pv),np.nan)
        if np.isfinite(pv).all():
            order=np.argsort(pv,kind='stable');adjusted[order]=np.minimum(1,np.maximum.accumulate((len(pv)-np.arange(len(pv)))*pv[order]))
        primary[col+'_holm']=adjusted
    aggregate=d.groupby(['mechanism','cell','method']).agg(response_mae_kwh=('response_mae_kwh','mean'),
        response_mae_sd=('response_mae_kwh','std'),response_mse_kwh2=('response_mse_kwh2','mean'),
        observed_pairs=('n_observed_pairs','mean'),n_seeds=('seed','size')).reset_index()
    return macro,primary,aggregate


def verify(cfg,tables,phase):
    d,c,m,a=(tables[x] for x in ('per_seed','certificate_per_seed','finite_menu_per_seed','menu_audit'))
    for name in ('per_seed','certificate_per_seed','finite_menu_per_seed','data_split_audit'):
        if tables[name].duplicated(GRAIN).any(): raise AssertionError('Duplicate grain '+name)
    for x in (d,c,m):
        if not (x.n_source_fit_pairs+x.n_target_fit_pairs+x.n_target_audit_pairs==x.n_observed_pairs).all(): raise AssertionError('Cost mismatch')
        if not (x.n_physical_rollouts==2*x.n_observed_pairs).all(): raise AssertionError('Pair/rollout mismatch')
        if (x.n_target_fit_pairs+x.n_target_audit_pairs>72).any(): raise AssertionError('Target overspend')
    if not np.allclose(c.alpha_statistical+c.alpha_numerical,c.alpha_total,rtol=0,atol=1e-15): raise AssertionError('Alpha accounting')
    if (c.quantile_failure_bound>c.alpha_numerical+1e-15).any(): raise AssertionError('Numerical tolerance invalid')
    j=c.merge(m,on=GRAIN,suffixes=('_cert','_menu'),validate='one_to_one')
    if abs(j.deployed_menu_mse_kwh2-j.menu_mse_kwh2).max()>1e-12: raise AssertionError('Risk calculation mismatch')
    if (c.family_confidence_event_contains_truth & c.margin_failure_adoption).any(): raise AssertionError('Certificate implication violated')
    if d.anchor_max_change_kwh.max()>1e-10: raise AssertionError('Frozen anchors changed')
    if d.increment_violation_rate.max()>0 or d.operating_violation_rate.max()>0: raise AssertionError('Physical constraints failed')
    if (c.loc[~c.accepted,'deployed_lambda']!=0).any(): raise AssertionError('Fallback failed')
    if not tables['data_split_audit'].planned_before_audit_outcomes.all(): raise AssertionError('Plan timing')
    if phase=='base':
        for keys,g in a.groupby(['seed','mechanism','cell']):
            for old,new in [('common_k4_uniform','common_k4_joint'),('common_k2_uniform','common_k2_joint'),('family4_legacy','family4_joint')]:
                x=g[g.method==old].sort_values('point_index');y=g[g.method==new].sort_values('point_index')
                for col in ('replications','observed_mean','reference_prediction','directions_json'):
                    if not np.array_equal(x[col],y[col]): raise AssertionError('Matched audit changed '+col)
        for name,n in [('target36_uniform',12),('target36_menu18',18),('target36_menu36',36)]:
            if not (a[a.method==name].replications==36//n).all(): raise AssertionError('Diversity repeats')
    return dict(unique_grains=True,cost_accounting=True,alpha_budget=True,
                numerical_tolerance_bound=True,certificate_implication=True,
                anchors_preserved=True,physical_constraints=True,fit_audit_disjoint=True,
                matched_audits=True,independent_test_after_decisions=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--debug',action='store_true')
    ap.add_argument('--phase',choices=['base','joint'],default='base');args=ap.parse_args()
    out=Path(args.output)
    if not out.is_absolute() or HERE not in out.parents: raise ValueError('Output must be inside v9/physical')
    out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((HERE/'protocol.json').read_text())
    lock=None if args.debug else validate_lock()
    if args.phase=='joint' and not args.debug:
        gate=json.loads((HERE/'results/next_stage_gate.json').read_text())
        if not gate['proceed_to_joint_allocation']: raise RuntimeError('Prespecified expansion gate did not pass')
    seeds=cfg['debug_seeds'] if args.debug else cfg['seeds' if args.phase=='base' else 'joint_seeds']
    start=time.perf_counter();collections={};models=[]
    (out/'RUN_START.json').write_text(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),
        'protocol_sha256':sha(HERE/'protocol.json'),'phase':args.phase,'seeds':seeds},indent=2))
    for i,seed in enumerate(seeds):
        rows,fitted=run_seed(cfg,seed,args.phase)
        for name,values in rows.items(): collections.setdefault(name,[]).extend(values)
        models.extend(fitted)
        print(json.dumps({'seed_complete':seed,'done':i+1,'total':len(seeds),'elapsed':time.perf_counter()-start}),flush=True)
    tables={name:pd.DataFrame(values) for name,values in collections.items()}
    checks=verify(cfg,tables,args.phase)
    tables['macro_per_seed'],tables['primary_comparisons'],tables['aggregate']=summarize(cfg,tables,args.phase)
    if not args.debug: validate_lock()
    hashes={}
    for name,df in sorted(tables.items()):
        path=out/(name+'.csv');df.to_csv(path,index=False,float_format='%.17g');hashes[path.name]=sha(path)
    (out/'models.json').write_text(json.dumps(clean(models),sort_keys=True)+'\n')
    hashes['models.json']=sha(out/'models.json')
    c=tables['certificate_per_seed'];d=tables['per_seed'];accepted=d[d.accepted.eq(True)]
    summary=dict(version=cfg['version'],phase=args.phase,debug=args.debug,seeds=seeds,
        elapsed_seconds=time.perf_counter()-start,created_utc=datetime.now(timezone.utc).isoformat(),
        runtime_versions=versions(),row_counts={n:len(v) for n,v in tables.items()},
        certificate_adoptions=int(c.accepted.sum()),fixed_menu_harmful_adoptions=int(c.harmful_adoption.sum()),
        fixed_menu_margin_failures=int(c.margin_failure_adoption.sum()),
        confidence_event_failures=int((~c.family_confidence_event_contains_truth).sum()),
        accepted_continuous_mse_harm=int((accepted.delta_frozen_mse_kwh2>1e-12).sum()),
        accepted_continuous_mae_harm=int((accepted.delta_frozen_mae_kwh>1e-12).sum()),
        protocol_sha256=sha(HERE/'protocol.json'),lock_sha256=sha(HERE/'protocol_lock.json') if lock else None,
        csv_and_models_sha256=hashes,verification=checks)
    (out/'summary.json').write_text(json.dumps(clean(summary),indent=2)+'\n')
    if args.phase=='base':
        p=tables['primary_comparisons'];eligible=p[p.id.isin(['uniform_joint_vs_bonferroni','contrast_joint_vs_bonferroni'])]
        passed=eligible[(eligible.relative_change_percent<=-1)&(eligible.p_t_holm<.05)]
        gate=dict(proceed_to_joint_allocation=bool(len(passed)),passing_contrasts=passed.id.tolist(),
            rule='At least one of the two predeclared certificate-only contrasts has >=1% mean MAE reduction and Holm4 t p<.05. This is a research expansion gate, not deployment approval.',
            new_independent_seeds=cfg['joint_seeds'],observed_results_sha256=hashes['primary_comparisons.csv'])
        (out/'next_stage_gate.json').write_text(json.dumps(clean(gate),indent=2)+'\n')
    print(json.dumps(clean(summary)),flush=True)


if __name__=='__main__': main()
