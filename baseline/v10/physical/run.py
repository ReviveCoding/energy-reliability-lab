"""Frozen CPU experiment for unknown-noise PhysicalTwin audits."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse, hashlib, json, time, platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t, binomtest, beta
import core

HERE=Path(__file__).resolve().parent
GRAIN=['seed','mechanism','cell','noise_mode','method']


def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x


def write_json(path,value):
    Path(path).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(json.dumps(clean(x),sort_keys=True).encode()).hexdigest()
def rng(cfg,seed,stream): return np.random.default_rng(np.random.SeedSequence([cfg['entropy'],seed,stream]))
def bank_values(b): return {k:getattr(b,k) for k in ('s0','temperature','u0','u1')}


def runtime():
    return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)


def lock():
    dest=HERE/'protocol_lock.json'
    if dest.exists(): raise RuntimeError('Refusing to overwrite an existing final lock')
    files={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.glob('*.py'))}
    files['protocol.json']=sha(HERE/'protocol.json')
    deps={str(p.relative_to(core.LAB)):sha(p) for version in ['v4','v5','v8','v9']
          for p in sorted((core.LAB/version/'physical').glob('*.py'))}
    write_json(dest,dict(created_utc=datetime.now(timezone.utc).isoformat(),files=files,
                         frozen_dependencies=deps,runtime=runtime(),final_results_seen=False))
    return dest


def validate_lock():
    record=json.loads((HERE/'protocol_lock.json').read_text())
    for name,h in record['files'].items():
        if sha(HERE/name)!=h: raise AssertionError('Changed locked source: '+name)
    for name,h in record['frozen_dependencies'].items():
        if sha(core.LAB/name)!=h: raise AssertionError('Changed dependency: '+name)
    if record['runtime']!=runtime(): raise AssertionError('Runtime differs from lock')
    return record


def run_seed(cfg,seed,quick=False):
    box=cfg['gray_box'];ns=core.ref.anchor_system()[-1];nominal=cfg['nominal_sigma']
    source=core.ref.make_bank(rng(cfg,seed,10),72)
    target=core.ref.make_bank(rng(cfg,seed,20),72)
    audit=core.ref.make_bank(rng(cfg,seed,30),12)
    target_banks=core.legacy.factorial_banks(target);audit_banks=core.legacy.factorial_banks(audit)
    source_noise=rng(cfg,seed,14).normal(0,nominal,72)
    target_noise=rng(cfg,seed,21).normal(0,nominal,72)
    frozen=core.frozen_physics(box)
    frozen_hash=digest(frozen.coefficients)
    pending=[];plans=[];plan_rows=[];model_rows=[];queries=[]
    draws=4096 if quick else cfg['quantile_simulations']
    for mi,(mechanism,strength) in enumerate(cfg['mechanisms'].items()):
        sy=core.legacy.residual_response(source,strength)+source_noise
        for ci,cell in enumerate(cfg['cells']):
            tb,degraded=target_banks[cell]
            y=core.legacy.residual_response(tb,strength,degraded)+target_noise
            b36=core.legacy.subset(tb,np.arange(36))
            f36=core.fit_models(b36,y[:36],nominal,box)
            f72=core.fit_models(tb,y,nominal,box)
            pooled=core.fit_models(core.concatenate_banks(source,b36),np.r_[sy,y[:36]],nominal,box)
            candidates=[pooled['gray4'],pooled['gray7'],f36['gray4'],f36['gray7']]
            names=['pooled72_36_gray4','pooled72_36_gray7','target36_gray4','target36_gray7']
            controls=[('frozen_base',frozen,0),('target36_unchecked',f36['gray7'],36),
                      ('target72_unchecked',f72['gray7'],72)]
            meta=dict(seed=seed,mechanism=mechanism,cell=cell)
            menu=audit_banks[cell][0]
            reference=core.v5.predict(frozen,menu,ns)
            pred=np.column_stack([core.v5.predict(m,menu,ns) for m in candidates])
            for method in cfg['audit_methods']:
                single=method=='target_joint_t'
                cand=[f36['gray7']] if single else candidates
                cn=['target36_gray7'] if single else names
                cp=core.v5.predict(cand[0],menu,ns)[:,None] if single else pred
                # Common numerical streams isolate critical-law changes; all are pre-audit.
                plan=core.make_plan(reference,cp,cn,method,rng(cfg,seed,10000+mi*100+ci),
                    cfg['audit_pairs'],cfg['alpha'],draws,cfg['numerical_alpha'],nominal)
                ph=digest(dict(reference=plan.reference,directions=plan.directions,counts=plan.counts,
                               critical=plan.critical,method=method,df=plan.df))
                plans.append((meta,frozen,cand,plan,ph))
                plan_rows.append(meta|dict(method=method,plan_sha256=ph,menu_sha256=digest(bank_values(menu)),
                    counts_json=json.dumps(plan.counts.tolist()),candidates_sha256=digest(cp),
                    planned_before_audit=True,fit_audit_disjoint=True,critical=plan.critical,df=plan.df,
                    quantile_draws=plan.quantile_draws,order_index=plan.order_index,
                    numerical_failure_bound=plan.numerical_failure_bound,alpha_numerical=plan.numerical_alpha,
                    n_source_fit_pairs=0 if single else 72,n_target_fit_pairs=36,n_target_audit_pairs=36))
            pending.extend((meta|dict(method=n,n_source_fit_pairs=0,n_target_fit_pairs=cost,n_target_audit_pairs=0),model)
                           for n,model,cost in controls)
            for role,values in [('source_fit',sy),('target_fit',y)]:
                for i,value in enumerate(values):
                    queries.append(meta|dict(noise_mode='shared_fit',data_role=role,point_index=i,
                                             replication=0,observed_response=value))
    # Noise is first observed only after all candidate and audit plans have been built.
    cert_rows=[];candidate_rows=[];menu_rows=[];deployed=[]
    for ni,mode in enumerate(cfg['noise_modes']):
        noise=core.gaussian_noise(rng(cfg,seed,30000+ni),mode,12,36,nominal)
        for meta,reference,candidates,plan,ph in plans:
            mechanism,cell=meta['mechanism'],meta['cell']
            truth=core.legacy.residual_response(audit_banks[cell][0],cfg['mechanisms'][mechanism],audit_banks[cell][1])
            observations=truth[:,None]+noise
            oracle_sigma=nominal*(1.5 if mode=='gaussian_scale150' else 1.)
            decision=core.decide(plan,observations,cfg['practical_menu_margin'],oracle_sigma if plan.method=='oracle_repeat_gaussian' else None)
            g=plan.directions.T@(plan.weights*(truth-plan.reference))
            events=decision['moment_lower']<=g+1e-12
            j=decision['selected_index'];lam=decision['deployed_lambda']
            dp=plan.reference+lam*plan.directions[:,j]
            mse=float(plan.weights@(dp-truth)**2);rmse=float(plan.weights@(plan.reference-truth)**2)
            single=plan.method=='target_joint_t'
            m=meta|dict(noise_mode=mode,method=plan.method,n_source_fit_pairs=0 if single else 72,
                        n_target_fit_pairs=36,n_target_audit_pairs=36)
            model=core.deploy(reference,candidates,decision,box)
            deployed.append((m,model))
            cert_rows.append(m|dict(n_observed_pairs=sum(m[k] for k in ('n_source_fit_pairs','n_target_fit_pairs','n_target_audit_pairs')),
                plan_sha256=ph,known_sigma_used=plan.method in ('legacy_fixed_gaussian','repeat_fixed_gaussian','oracle_repeat_gaussian'),
                oracle_control=plan.method=='oracle_repeat_gaussian',certificate_assumptions_satisfied=core.contract_valid(plan.method,mode),
                estimated_sigma=decision['estimated_sigma'],df=plan.df,critical=plan.critical,
                event_contains_truth=bool(events.all()),accepted=decision['accepted'],deployed_lambda=lam,
                selected_candidate=decision['selected_name'],selected_upper=decision['upper'][j],
                menu_reference_mse=rmse,menu_deployed_mse=mse,
                harmful_adoption=bool(decision['accepted'] and mse>rmse+1e-12),
                practical_margin_failure=bool(decision['accepted'] and mse-rmse>=-cfg['practical_menu_margin']+1e-12),
                alpha=cfg['alpha'],certificate_scope='conditional_fixed_menu_MSE',population_mae_certificate=False))
            for k,name in enumerate(plan.names):
                lk=decision['candidate_lambda'][k]
                true_delta=decision['second'][k]*lk**2-2*g[k]*lk
                candidate_rows.append(m|dict(candidate=name,moment=decision['moment'][k],true_moment=g[k],
                    standard_error=decision['standard_error'][k],lower=decision['moment_lower'][k],
                    lambda_value=lk,upper=decision['upper'][k],true_menu_difference=true_delta,
                    bound_covers=bool(decision['upper'][k]>=true_delta-1e-12)))
            for i,n in enumerate(plan.counts):
                menu_rows.append(m|dict(point_index=i,replications=int(n),observed_mean=decision['observed_means'][i],
                    reference=plan.reference[i],directions_json=json.dumps(plan.directions[i].tolist()),plan_sha256=ph))
            model_rows.append(m|dict(coefficients=model.coefficients,constrained=model.constrained,minimum_slack=model.min_slack))
        # All alternative methods are paired analyses of one budgeted response ledger.
        for mechanism,strength in cfg['mechanisms'].items():
            for cell in cfg['cells']:
                truth=core.legacy.residual_response(audit_banks[cell][0],strength,audit_banks[cell][1])
                relevant=[p.counts for m,_,_,p,_ in plans if m['mechanism']==mechanism and m['cell']==cell]
                maximum=np.max(relevant,axis=0)
                for i,n in enumerate(maximum):
                    for j in range(int(n)):
                        queries.append(dict(seed=seed,mechanism=mechanism,cell=cell,noise_mode=mode,
                            data_role='audit',point_index=i,replication=j,observed_response=truth[i]+noise[i,j]))
        deployed.extend((m|dict(noise_mode=mode),model) for m,model in pending)
    # Independent continuous evaluation bank is constructed after all decisions.
    test=core.ref.make_bank(rng(cfg,seed,40000),cfg['test_pairs'])
    test_banks=core.legacy.factorial_banks(test)
    rows=[]
    for meta,model in deployed:
        b,degraded=test_banks[meta['cell']]
        metrics=core.v5.evaluate(model,b,cfg['mechanisms'][meta['mechanism']],degraded,ns)
        total=sum(meta[k] for k in ('n_source_fit_pairs','n_target_fit_pairs','n_target_audit_pairs'))
        if total>144 or meta['n_target_fit_pairs']+meta['n_target_audit_pairs']>72:
            raise AssertionError('Acquisition budget exceeded')
        rows.append(meta|metrics|dict(n_observed_pairs=total,n_physical_rollouts=2*total,
                    constrained=model.constrained,constraint_min_slack=model.min_slack))
    if digest(frozen.coefficients)!=frozen_hash: raise AssertionError('Frozen fallback changed')
    return dict(per_seed=rows,certificates=cert_rows,candidate_bounds=candidate_rows,
                audit_plans=plan_rows,menu_audit=menu_rows,query_ledger=queries),model_rows


def paired(a,b):
    if not a.index.equals(b.index):raise AssertionError('Paired seeds disagree')
    d=np.asarray(a-b,float);n=len(d);mean=float(d.mean());sd=float(d.std(ddof=1))
    se=sd/np.sqrt(n)
    p=float(2*t.sf(abs(mean)/se,n-1)) if se>0 else (1. if mean==0 else 0.)
    half=float(t.ppf(.975,n-1)*se)
    wins=int(np.sum(d < -1e-12));losses=int(np.sum(d > 1e-12))
    return dict(n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=mean,
                relative_change_percent=100*mean/float(b.mean()),ci95_low=mean-half,ci95_high=mean+half,
                p_t=p,p_sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
                wins=wins,losses=losses,ties=n-wins-losses)


def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.empty(len(p));value=0.
    for rank,j in enumerate(order):value=max(value,(len(p)-rank)*p[j]);out[j]=min(value,1.)
    return out


def summarize(cfg,out):
    rows=pd.read_csv(out/'per_seed.csv')
    if rows.duplicated(GRAIN).any():raise AssertionError('Duplicate result grain')
    macro=rows.groupby(['seed','noise_mode','method'],as_index=False).mean(numeric_only=True)
    macro.to_csv(out/'macro_per_seed.csv',index=False)
    rows.groupby(['noise_mode','method'],as_index=False).mean(numeric_only=True).to_csv(out/'aggregate.csv',index=False)
    prim=[]
    for spec in cfg['primary_comparisons']:
        subset=rows[rows.noise_mode.isin(spec['noise_modes'])]
        p=subset.groupby(['seed','method']).response_mae_kwh.mean().unstack()
        result=paired(p[spec['candidate']],p[spec['reference']])
        prim.append(dict(project='PhysicalTwin',phase='unknown_noise',id=spec['id'],family=spec['family'],
                         candidate=spec['candidate'],reference=spec['reference'],metric='response_mae_kwh',**result))
    prim=pd.DataFrame(prim)
    for _,ix in prim.groupby('family').groups.items():
        prim.loc[ix,'p_t_holm']=holm(prim.loc[ix,'p_t']);prim.loc[ix,'p_sign_holm']=holm(prim.loc[ix,'p_sign'])
    prim.to_csv(out/'primary_comparisons.csv',index=False)


def calibration(cfg,out,quick=False):
    """Independent repetitions of a fixed, prespecified four-direction geometry."""
    m=12;i=np.arange(m);w=np.full(m,1/m)
    d=np.column_stack([.02+.004*i,.025+.003*i,.018+.006*np.sin(i/2),.04-.001*i])
    reference=np.zeros(m);truth=.055+.005*np.cos(i/3)
    n=1000 if quick else cfg['calibration_trials']
    draws=4096 if quick else cfg['quantile_simulations']
    methods=['legacy_fixed_gaussian','repeat_fixed_gaussian','plugin_gaussian','bonferroni_t','joint_t','block_t']
    plans={name:core.make_plan(reference,d,['a','b','c','d'],name,rng(cfg,cfg['calibration_seed'],100),
            simulations=draws) for name in methods}
    records=[]
    for ni,mode in enumerate(cfg['noise_modes']):
        generator=rng(cfg,cfg['calibration_seed'],1000+ni)
        maxrep=max(int(p.counts.max()) for p in plans.values())
        noise=generator.normal(size=(n,m,maxrep))
        scale=np.linspace(.5,1.5,m)
        if mode=='gaussian_nominal':noise*=cfg['nominal_sigma']
        elif mode=='gaussian_scale150':noise*=cfg['nominal_sigma']*1.5
        elif mode=='gaussian_heteroscedastic':noise*=cfg['nominal_sigma']*scale[None,:,None]
        elif mode=='gaussian_correlated':
            shared=generator.normal(size=(n,1,maxrep))
            noise=cfg['nominal_sigma']*scale[None,:,None]*(np.sqrt(.6)*shared+np.sqrt(.4)*noise)
        else:noise=cfg['nominal_sigma']*generator.standard_t(4,size=(n,m,maxrep))/np.sqrt(2)
        for name,p in plans.items():
            mask=np.arange(maxrep)[None,:]<p.counts[:,None]
            means=np.sum(noise*mask[None,:,:],axis=2)/p.counts[None,:]
            ss=np.sum((noise-means[:,:,None])**2*mask[None,:,:],axis=(1,2))
            scale2=ss/(p.counts.sum()-m)
            error=means@(p.weights[:,None]*p.directions)
            if name=='block_t':
                b=int(p.counts[0]);rep=np.einsum('nmr,mk->nrk',noise[:,:,:b],p.weights[:,None]*p.directions)
                se=rep.std(axis=1,ddof=1)/np.sqrt(b)
            elif name in ('legacy_fixed_gaussian','repeat_fixed_gaussian'):
                se=np.broadcast_to(cfg['nominal_sigma']*np.sqrt(np.diag(p.covariance_unit)),error.shape)
            else:se=np.sqrt(scale2[:,None]*np.diag(p.covariance_unit)[None,:])
            fails=np.any(error>p.critical*se+1e-12,axis=1)
            g=p.directions.T@(p.weights*(truth-p.reference));second=np.sum(p.weights[:,None]*p.directions**2,axis=0)
            lower=g[None,:]+error-p.critical*se
            lam=np.clip(lower/second[None,:],0,1)
            upper=second[None,:]*lam**2-2*lower*lam
            selected=np.argmin(upper,axis=1);idx=np.arange(n)
            accepted=upper[idx,selected]<-cfg['practical_menu_margin']
            selected_lam=lam[idx,selected]*accepted
            delta=second[selected]*selected_lam**2-2*g[selected]*selected_lam
            count=int(fails.sum())
            ci_lo=0. if count==0 else float(beta.ppf(.025,count,n-count+1))
            ci_hi=1. if count==n else float(beta.ppf(.975,count+1,n-count))
            records.append(dict(noise_mode=mode,method=name,independent_trials=n,event_failures=count,
                failure_rate=count/n,cp95_low=ci_lo,cp95_high=ci_hi,nominal_alpha=cfg['alpha'],
                assumptions_satisfied=core.contract_valid(name,mode),accepted_rate=float(accepted.mean()),
                harmful_adoptions=int(np.sum(delta>1e-12)),practical_margin_failures=int(np.sum(accepted&(delta>=-cfg['practical_menu_margin']))),
                mean_menu_mse_difference=float(delta.mean()),critical=p.critical,df=p.df,
                numerical_failure_probability=p.numerical_alpha,geometry='prespecified_fixed_12point_4direction'))
    pd.DataFrame(records).to_csv(out/'independent_calibration.csv',index=False)


def execute(cfg,out,seeds,quick=False):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'per_seed.csv').exists():raise RuntimeError('Refusing to overwrite final result files')
    combined={};allmodels=[];start=time.monotonic()
    for index,seed in enumerate(seeds):
        tables,models=run_seed(cfg,seed,quick)
        for name,records in tables.items():combined.setdefault(name,[]).extend(records)
        allmodels.extend(models)
        print(json.dumps(dict(completed_seed=seed,done=index+1,total=len(seeds),elapsed_seconds=round(time.monotonic()-start,2))),flush=True)
    for name,records in combined.items():
        df=pd.DataFrame(records)
        if name=='query_ledger':df.to_csv(out/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
        else:df.to_csv(out/(name+'.csv'),index=False)
    write_json(out/'models.json',allmodels)
    summarize(cfg,out);calibration(cfg,out,quick)
    write_json(out/'RUN.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),seeds=seeds,
        debug=quick,runtime=runtime(),elapsed_seconds=time.monotonic()-start,
        files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print(json.dumps(dict(finished=True,output=str(out),elapsed_seconds=round(time.monotonic()-start,2))),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['debug','final','reproduce','lock'],required=True)
    args=parser.parse_args();cfg=json.loads((HERE/'protocol.json').read_text())
    if args.phase=='lock':print(lock());return
    if args.phase=='debug':execute(cfg,HERE/'debug',cfg['debug_seeds'],True);return
    validate_lock()
    execute(cfg,HERE/('results' if args.phase=='final' else 'reproduction'),cfg['test_seeds'])
    validate_lock()


if __name__=='__main__':main()
