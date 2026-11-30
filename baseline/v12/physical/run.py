"""Frozen CPU-only v12 focused-audit experiment."""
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
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if isinstance(x,np.ndarray):return clean(x.tolist())
    if isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x):return None
    return x


def write_json(path,value):
    Path(path).write_text(json.dumps(clean(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(clean(x),sort_keys=True).encode()).hexdigest()
def rng(cfg,seed,stream):return np.random.default_rng(np.random.SeedSequence([cfg['entropy'],seed,stream]))
def runtime():return dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__)
def tag(value):return str(value).replace('.','p')


def seed_collision_check(cfg):
    """Scan all restored old JSON seed fields, retaining their file provenance."""
    old={}
    def visit(obj,path,key=''):
        if isinstance(obj,dict):
            for k,v in obj.items():visit(v,path,k)
        elif isinstance(obj,list):
            for v in obj:visit(v,path,key)
        elif isinstance(obj,int) and 'seed' in key.lower():
            old.setdefault(obj,[]).append(str(path.relative_to(core.LAB)))
    for version in range(1,12):
        for path in (core.LAB/f'v{version}').rglob('*.json'):
            try:visit(json.loads(path.read_text()),path)
            except (ValueError,UnicodeError):pass
    proposed=cfg['development_seeds']+cfg['test_seeds']+[cfg['calibration_seed']]
    collisions={str(s):old[s] for s in proposed if s in old}
    if collisions:raise AssertionError('Old seed collision: '+str(collisions))
    if len(set(proposed))!=len(proposed):raise AssertionError('Development/final overlap')
    return dict(no_collision=True,scanned_old_seed_values=len(old),proposed_seeds=proposed,
                scope='All integer values in seed-named fields of restored v1-v11 JSON files')


def lock():
    dest=HERE/'protocol_lock.json'
    if dest.exists():raise RuntimeError('Refusing to replace final lock')
    if not (HERE/'SELECTED_PARAMETERS.json').exists():raise RuntimeError('Development selection required')
    cfg=json.loads((HERE/'protocol.json').read_text())
    files={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}
    files.update({p:sha(HERE/p) for p in ['protocol.json','SELECTED_PARAMETERS.json','PRECHECK.json']})
    deps={str(p.relative_to(core.LAB)):sha(p) for v in [4,5,8,9,10,11]
          for p in sorted((core.LAB/f'v{v}/physical').glob('*.py'))}
    write_json(dest,dict(created_utc=datetime.now(timezone.utc).isoformat(),files=files,
        frozen_dependencies=deps,runtime=runtime(),seed_check=seed_collision_check(cfg),final_results_seen=False))
    return dest


def validate_lock():
    rec=json.loads((HERE/'protocol_lock.json').read_text())
    for name,h in rec['files'].items():
        if sha(HERE/name)!=h:raise AssertionError('Changed locked source: '+name)
    for name,h in rec['frozen_dependencies'].items():
        if sha(core.LAB/name)!=h:raise AssertionError('Changed dependency: '+name)
    if runtime()!=rec['runtime']:raise AssertionError('Runtime mismatch')
    return rec


def run_seed(cfg,seed,out,development=False,quick=False):
    box=cfg['gray_box']; ns=core.ref.anchor_system()[-1]; sigma=cfg['nominal_sigma']
    source=core.ref.make_bank(rng(cfg,seed,10),72)
    target=core.ref.make_bank(rng(cfg,seed,20),144)
    audit=core.ref.make_bank(rng(cfg,seed,30),12)
    target_banks=core.legacy.factorial_banks(target);audit_banks=core.legacy.factorial_banks(audit)
    sn=rng(cfg,seed,14).normal(0,sigma,72);tn=rng(cfg,seed,21).normal(0,sigma,144)
    frozen=core.frozen_physics(box); frozen_hash=digest(frozen.coefficients)
    selection=None if development else json.loads((HERE/'SELECTED_PARAMETERS.json').read_text())
    draws=4096 if quick else cfg['quantile_simulations']
    plans=[];planned=[];controls=[];fit_models=[];queries=[];footprints=[]
    for mi,(mechanism,strength) in enumerate(cfg['mechanisms'].items()):
        sy=core.legacy.residual_response(source,strength)+sn
        for ci,cell in enumerate(cfg['cells']):
            tb,degraded=target_banks[cell]; y=core.legacy.residual_response(tb,strength,degraded)+tn
            banks={n:core.legacy.subset(tb,np.arange(n)) for n in [36,72,108,144]}
            fits={n:core.fit_models(banks[n],y[:n],sigma,box) for n in banks}
            pooled=core.fit_models(core.concatenate_banks(source,banks[36]),np.r_[sy,y[:36]],sigma,box)
            families={'legacy':core.candidate_family(pooled,fits[36],'pooled72_36'),
                      'target108':core.candidate_family(fits[108],fits[36],'target108'),
                      'target72':core.candidate_family(fits[72],fits[36],'target72')}
            specs=[('legacy_joint','legacy','joint_t',72,36,36,None),
                   ('target108_joint','target108','joint_t',0,108,36,None),
                   ('legacy_block3','legacy','block_t',72,36,36,None),
                   ('target108_block3','target108','block_t',0,108,36,None),
                   ('target72_block3','target72','block_t',0,72,36,None),
                   ('target72_block6','target72','block_t',0,72,72,None)]
            for contract,family,algorithm,ntarget,naudit in [('iid','target108','joint_t',108,36),('corr','target72','block_t',72,72)]:
                strategies=cfg['focus_strategies'] if development else [selection['selected_'+contract]]
                for strategy in strategies:
                    name=contract+'_'+strategy if development else 'selected_'+contract
                    specs.append((name,family,algorithm,0,ntarget,naudit,strategy))
            meta=dict(seed=seed,mechanism=mechanism,cell=cell)
            menu=audit_banks[cell][0];reference=core.v5.predict(frozen,menu,ns)
            for method,family,algorithm,nsource,ntarget,naudit,focus in specs:
                candidates,names=families[family]
                pred=np.column_stack([core.v5.predict(m,menu,ns) for m in candidates])
                plan=core.make_plan(reference,pred,names,algorithm,rng(cfg,seed,10000+mi*100+ci),
                    total=naudit,alpha=cfg['alpha'],simulations=draws,beta=cfg['numerical_alpha'],nominal_sigma=sigma)
                if focus:
                    plan=core.focus_plan(plan,focus)
                    if focus=='singleton':candidates=[candidates[1]];names=[names[1]]
                pred=np.column_stack([core.v5.predict(m,menu,ns) for m in candidates])
                costs=core.cost(nsource,ntarget,naudit)
                ph=digest(dict(reference=plan.reference,directions=plan.directions,counts=plan.counts,
                    critical=plan.critical,method=method,df=plan.df,coefficients=[m.coefficients for m in candidates]))
                md=meta|dict(method=method,certificate_algorithm=algorithm)|costs
                plans.append((md,frozen,candidates,plan,ph))
                planned.append(md|dict(plan_sha256=ph,counts_json=json.dumps(plan.counts.tolist()),
                    candidates_sha256=digest(pred),critical_json=json.dumps(clean(plan.critical)),critical_min=float(np.min(plan.critical)),critical_max=float(np.max(plan.critical)),df=plan.df,
                    planned_before_audit=True,quantile_draws=plan.quantile_draws,
                    order_index=plan.order_index,numerical_failure_bound=plan.numerical_failure_bound))
                fit_models.append(md|dict(plan_sha256=ph,candidate_names=names,
                    coefficients=[m.coefficients for m in candidates]))
                for role,n in [('source_fit',nsource),('target_fit',ntarget)]:
                    for j in range(n):footprints.append(meta|dict(method=method,role=role,point_index=j,replication=0))
                for j,n in enumerate(plan.counts):
                    for rep in range(int(n)):footprints.append(meta|dict(method=method,role='audit',point_index=j,replication=rep))
            controls.append((meta|dict(method='frozen_base',certificate_algorithm='none')|core.cost(0,0,0),frozen))
            for n in [36,72,108,144]:
                controls.append((meta|dict(method=f'target{n}_unchecked',certificate_algorithm='none')|core.cost(0,n,0),fits[n]['gray7']))
                for j in range(n):footprints.append(meta|dict(method=f'target{n}_unchecked',role='target_fit',point_index=j,replication=0))
            for role,values in [('source_fit',sy),('target_fit',y)]:
                queries.extend(meta|dict(noise_mode='shared_fit',data_role=role,point_index=i,
                    replication=0,observed_response=value) for i,value in enumerate(values))
    # Durable per-seed fitted model / audit plan lock exists before audit noise.
    model_lock=out/'model_locks'/f'seed_{seed}.json';model_lock.parent.mkdir(parents=True,exist_ok=True)
    if model_lock.exists():raise RuntimeError('Refusing to overwrite a model lock')
    write_json(model_lock,dict(seed=seed,audit_observations_seen=False,plans=planned,models=fit_models))
    pre_hash=sha(model_lock)
    certs=[];bounds=[];menu_rows=[];deployed=[];models_out=[]
    for ni,mode in enumerate(cfg['noise_modes']):
        noise=core.gaussian_noise(rng(cfg,seed,30000+ni),mode,12,36,sigma)
        for meta,base,candidates,plan,ph in plans:
            cell=meta['cell'];mechanism=meta['mechanism']
            truth=core.legacy.residual_response(audit_banks[cell][0],cfg['mechanisms'][mechanism],audit_banks[cell][1])
            observations=truth[:,None]+noise
            dec=core.decide(plan,observations,cfg['practical_menu_margin'])
            g=plan.directions.T@(plan.weights*(truth-plan.reference));j=dec['selected_index'];lam=dec['deployed_lambda']
            pred=plan.reference+lam*plan.directions[:,j]
            mse=float(plan.weights@(pred-truth)**2);base_mse=float(plan.weights@(plan.reference-truth)**2)
            md=meta|dict(noise_mode=mode)
            model=core.deploy(base,candidates,dec,box);deployed.append((md,model))
            certs.append(md|dict(plan_sha256=ph,event_contains_truth=bool(np.all(dec['moment_lower']<=g+1e-12)),
                accepted=dec['accepted'],deployed_lambda=lam,selected_candidate=dec['selected_name'],
                selected_upper=dec['upper'][j],estimated_sigma=dec['estimated_sigma'],critical_json=json.dumps(clean(plan.critical)),critical_min=float(np.min(plan.critical)),critical_max=float(np.max(plan.critical)),df=plan.df,
                menu_reference_mse=base_mse,menu_deployed_mse=mse,
                harmful_adoption=bool(dec['accepted'] and mse>base_mse+1e-12),
                practical_margin_failure=bool(dec['accepted'] and mse-base_mse>=-cfg['practical_menu_margin']+1e-12),
                certificate_assumptions_satisfied=core.contract_valid(plan.method,mode),
                certificate_scope='conditional_fixed_menu_MSE',population_mae_certificate=False))
            for k,name in enumerate(plan.names):
                lk=dec['candidate_lambda'][k];true_delta=dec['second'][k]*lk**2-2*g[k]*lk
                bounds.append(md|dict(candidate=name,true_moment=g[k],moment=dec['moment'][k],
                    standard_error=dec['standard_error'][k],lower=dec['moment_lower'][k],lambda_value=lk,
                    upper=dec['upper'][k],true_menu_difference=true_delta,bound_covers=bool(dec['upper'][k]>=true_delta-1e-12)))
            for i,n in enumerate(plan.counts):menu_rows.append(md|dict(point_index=i,replications=int(n),
                observed_mean=dec['observed_means'][i],reference=plan.reference[i],
                directions_json=json.dumps(plan.directions[i].tolist()),plan_sha256=ph))
            models_out.append(md|dict(coefficients=model.coefficients,min_slack=model.min_slack))
        for mechanism,strength in cfg['mechanisms'].items():
            for cell in cfg['cells']:
                truth=core.legacy.residual_response(audit_banks[cell][0],strength,audit_banks[cell][1])
                maximum=np.max([p.counts for m,_,_,p,_ in plans if m['mechanism']==mechanism and m['cell']==cell],axis=0)
                for i,n in enumerate(maximum):
                    for j in range(int(n)):queries.append(dict(seed=seed,mechanism=mechanism,cell=cell,noise_mode=mode,
                        data_role='audit',point_index=i,replication=j,observed_response=truth[i]+noise[i,j]))
        deployed.extend((m|dict(noise_mode=mode),model) for m,model in controls)
    if sha(model_lock)!=pre_hash:raise AssertionError('Pre-audit model lock changed')
    # Continuous test outcomes are generated only after every deployment decision.
    test=core.ref.make_bank(rng(cfg,seed,40000),cfg['test_pairs']);tests=core.legacy.factorial_banks(test)
    rows=[]
    for md,model in deployed:
        b,degraded=tests[md['cell']]
        if md['n_observed_pairs']>144:raise AssertionError('Policy acquisition budget exceeded')
        metrics=core.v5.evaluate(model,b,cfg['mechanisms'][md['mechanism']],degraded,ns)
        rows.append(md|metrics|dict(constrained=model.constrained,constraint_min_slack=model.min_slack))
    if digest(frozen.coefficients)!=frozen_hash:raise AssertionError('Frozen physics changed')
    return dict(per_seed=rows,certificates=certs,candidate_bounds=bounds,audit_plans=planned,
        menu_audit=menu_rows,query_ledger=queries,policy_footprints=footprints),models_out


def paired(a,b):
    if not a.index.equals(b.index):raise AssertionError('Paired seeds disagree')
    d=np.asarray(a-b,float);n=len(d);mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(n))
    p=float(2*t.sf(abs(mean)/se,n-1)) if se>0 else (1. if mean==0 else 0.)
    half=float(t.ppf(.975,n-1)*se);wins=int(np.sum(d < -1e-12));losses=int(np.sum(d > 1e-12))
    return dict(n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=mean,
        relative_change_percent=100*mean/float(b.mean()),ci95_low=mean-half,ci95_high=mean+half,p_t=p,
        p_sign=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,wins=wins,losses=losses,ties=n-wins-losses)


def holm(p):
    p=np.asarray(p,float);order=np.argsort(p);out=np.empty(len(p));value=0.
    for rank,j in enumerate(order):value=max(value,(len(p)-rank)*p[j]);out[j]=min(value,1.)
    return out


def summarize(cfg,out,development=False):
    rows=pd.read_csv(out/'per_seed.csv')
    if rows.duplicated(GRAIN).any():raise AssertionError('Duplicate result grain')
    rows.groupby(['seed','noise_mode','method'],as_index=False).mean(numeric_only=True).to_csv(out/'macro_per_seed.csv',index=False)
    rows.groupby(['noise_mode','method'],as_index=False).mean(numeric_only=True).to_csv(out/'aggregate.csv',index=False)
    if development:
        scores=[];selected={}
        for contract,modes in [('iid',['gaussian_nominal','gaussian_scale150']),('corr',['gaussian_correlated'])]:
            q=rows[rows.noise_mode.isin(modes)]
            options=[]
            for strategy in cfg['focus_strategies']:
                method=contract+'_'+strategy
                options.append(dict(contract=contract,strategy=strategy,method=method,mean_response_mae_kwh=float(q[q.method==method].response_mae_kwh.mean())))
            best=min(options,key=lambda x:(round(x['mean_response_mae_kwh'],12),cfg['focus_strategies'].index(x['strategy'])))
            selected['selected_'+contract]=best['strategy'];scores.extend(options)
        write_json(HERE/'SELECTED_PARAMETERS.json',dict(**selected,selection_source='development_only',development_seeds=cfg['development_seeds'],final_results_seen=False,selection_scores=scores,development_per_seed_sha256=sha(out/'per_seed.csv')))
        print(json.dumps(selected),flush=True)
        return
    if rows.seed.nunique()<2:return
    prim=[]
    for spec in cfg['primary_comparisons']:
        subset=rows[rows.noise_mode.isin(spec['noise_modes'])]
        pivot=subset.groupby(['seed','method']).response_mae_kwh.mean().unstack()
        result=paired(pivot[spec['candidate']],pivot[spec['reference']])
        d=pivot[spec['candidate']]-(1-cfg['practical_mae_relative_improvement'])*pivot[spec['reference']]
        nf=sum(s['family']==spec['family'] for s in cfg['primary_comparisons'])
        high=float(d.mean()+t.ppf(1-.05/nf,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
        prim.append(dict(project='PhysicalTwin',id=spec['id'],family=spec['family'],candidate=spec['candidate'],
            reference=spec['reference'],metric='response_mae_kwh',practical_relative_margin=.01,
            practical_simultaneous95_high=high,**result))
    prim=pd.DataFrame(prim)
    for _,ix in prim.groupby('family').groups.items():
        prim.loc[ix,'p_t_holm']=holm(prim.loc[ix,'p_t']);prim.loc[ix,'p_sign_holm']=holm(prim.loc[ix,'p_sign'])
    prim['practical_confirmed']=(prim.practical_simultaneous95_high<0)&(prim.p_t_holm<.05)
    prim.to_csv(out/'primary_comparisons.csv',index=False)


def calibration(cfg,out,quick=False):
    m=12;i=np.arange(m);reference=np.zeros(m)
    d=np.column_stack([.02+.004*i,.025+.003*i,.018+.006*np.sin(i/2),.04-.001*i])
    truths={'beneficial':.055+.005*np.cos(i/3),'near_zero':np.zeros(m),
            'adversarial':-.002*(1+.2*np.cos(i/3))}
    n=1000 if quick else cfg['calibration_trials'];draws=4096 if quick else cfg['quantile_simulations']
    plans={name:core.make_plan(reference,d,['a','b','c','d'],algorithm,rng(cfg,cfg['calibration_seed'],100),
        total=total,simulations=draws) for name,algorithm,total in
        [('joint36','joint_t',36),('block36','block_t',36),('block72','block_t',72)]}
    selection=json.loads((HERE/'SELECTED_PARAMETERS.json').read_text())
    plans['selected_iid36']=core.focus_plan(plans['joint36'],selection['selected_iid'])
    plans['selected_corr72']=core.focus_plan(plans['block72'],selection['selected_corr'])
    records=[];raw=[];plan_records=[]
    for name,p in plans.items():plan_records.append(dict(method=name,counts=p.counts,critical_json=json.dumps(clean(p.critical)),critical_min=float(np.min(p.critical)),critical_max=float(np.max(p.critical)),df=p.df,
        directions=p.directions,numerical_failure_probability=p.numerical_alpha,pre_outcome=True))
    write_json(out/'calibration_plan_lock.json',dict(plans=plan_records,truth_geometries=truths,seed=cfg['calibration_seed']))
    for ni,mode in enumerate(cfg['noise_modes']):
        generator=rng(cfg,cfg['calibration_seed'],1000+ni);maxrep=max(int(p.counts.max()) for p in plans.values())
        noise=generator.normal(size=(n,m,maxrep));scale=np.linspace(.5,1.5,m)
        if mode=='gaussian_nominal':noise*=cfg['nominal_sigma']
        elif mode=='gaussian_scale150':noise*=1.5*cfg['nominal_sigma']
        elif mode=='gaussian_heteroscedastic':noise*=cfg['nominal_sigma']*scale[None,:,None]
        elif mode=='gaussian_correlated':noise=cfg['nominal_sigma']*scale[None,:,None]*(np.sqrt(.6)*generator.normal(size=(n,1,maxrep))+np.sqrt(.4)*noise)
        else:noise=cfg['nominal_sigma']*generator.standard_t(4,size=(n,m,maxrep))/np.sqrt(2)
        for name,p in plans.items():
            mask=np.arange(maxrep)[None,:]<p.counts[:,None]
            means=np.sum(noise*mask[None,:,:],axis=2)/p.counts[None,:]
            ss=np.sum((noise-means[:,:,None])**2*mask[None,:,:],axis=(1,2));s2=ss/(p.counts.sum()-m)
            error=means@(p.weights[:,None]*p.directions)
            if p.method=='block_t':
                b=int(p.counts[0]);rep=np.einsum('nmr,mk->nrk',noise[:,:,:b],p.weights[:,None]*p.directions)
                se=rep.std(axis=1,ddof=1)/np.sqrt(b)
            else:se=np.sqrt(s2[:,None]*np.diag(p.covariance_unit)[None,:])
            fail=np.any(error>p.critical*se+1e-12,axis=1);nf=int(fail.sum())
            for geometry,truth in truths.items():
                g=p.directions.T@(p.weights*(truth-p.reference));second=np.sum(p.weights[:,None]*p.directions**2,axis=0)
                lower=g[None,:]+error-p.critical*se;lam=np.clip(lower/second[None,:],0,1)
                upper=second[None,:]*lam**2-2*lower*lam;j=np.argmin(upper,axis=1);ix=np.arange(n)
                accepted=upper[ix,j]<-cfg['practical_menu_margin'];sl=lam[ix,j]*accepted
                delta=second[j]*sl**2-2*g[j]*sl;harm=delta>1e-12;nh=int(harm.sum())
                rec=dict(noise_mode=mode,method=name,geometry=geometry,independent_trials=n,event_failures=nf,
                    failure_rate=nf/n,cp95_low=0. if nf==0 else float(beta.ppf(.025,nf,n-nf+1)),
                    cp95_high=1. if nf==n else float(beta.ppf(.975,nf+1,n-nf)),nominal_alpha=cfg['alpha'],
                    assumptions_satisfied=core.contract_valid(p.method,mode),accepted_rate=float(accepted.mean()),
                    harmful_adoptions=nh,harm_rate=nh/n,harm_cp95_high=1. if nh==n else float(beta.ppf(.975,nh+1,n-nh)),
                    mean_menu_mse_difference=float(delta.mean()),critical_json=json.dumps(clean(p.critical)),critical_min=float(np.min(p.critical)),critical_max=float(np.max(p.critical)),df=p.df)
                records.append(rec)
                raw.append(pd.DataFrame(dict(trial=np.arange(n),noise_mode=mode,method=name,geometry=geometry,
                    event_failure=fail,accepted=accepted,selected_candidate=j,deployed_lambda=sl,
                    true_menu_mse_difference=delta,harmful_adoption=harm)))
    pd.DataFrame(records).to_csv(out/'independent_calibration.csv',index=False)
    pd.concat(raw,ignore_index=True).to_csv(out/'calibration_trials.csv.gz',index=False,compression=dict(method='gzip',mtime=0))


def execute(cfg,out,seeds,development=False,quick=False):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'per_seed.csv').exists() or (out/'model_locks').exists():raise RuntimeError('Refusing to overwrite run outputs')
    combined={};models=[];start=time.monotonic()
    for index,seed in enumerate(seeds):
        tables,m=run_seed(cfg,seed,out,development,quick)
        for name,records in tables.items():combined.setdefault(name,[]).extend(records)
        models.extend(m)
        print(json.dumps(dict(completed_seed=seed,done=index+1,total=len(seeds),elapsed_seconds=round(time.monotonic()-start,2))),flush=True)
    for name,records in combined.items():
        df=pd.DataFrame(records)
        if name in ['query_ledger','policy_footprints']:df.to_csv(out/(name+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
        else:df.to_csv(out/(name+'.csv'),index=False)
    write_json(out/'models.json',models)
    summarize(cfg,out,development)
    if not development:calibration(cfg,out,quick)
    write_json(out/'RUN.json',dict(completed_utc=datetime.now(timezone.utc).isoformat(),seeds=seeds,
        development=development,debug=quick,runtime=runtime(),cpu_only=True,threads=1,
        elapsed_seconds=time.monotonic()-start,files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()}))
    print(json.dumps(dict(finished=True,output=str(out),elapsed_seconds=round(time.monotonic()-start,2))),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['development','lock','final','reproduce','reproduce_first'],required=True)
    args=p.parse_args();cfg=json.loads((HERE/'protocol.json').read_text())
    if args.phase=='development':execute(cfg,HERE/'development',cfg['development_seeds'],development=True);return
    if args.phase=='lock':print(lock());return
    validate_lock()
    out={'final':'results','reproduce':'reproduction','reproduce_first':'reproduction_first'}[args.phase]
    seeds=cfg['test_seeds'][:1] if args.phase=='reproduce_first' else cfg['test_seeds']
    execute(cfg,HERE/out,seeds)
    validate_lock()


if __name__=='__main__':main()
