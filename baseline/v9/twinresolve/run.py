from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from scipy.stats import t,ttest_1samp,binomtest
from bridge import ROOT,baseline,oracle,v3,v4
from future import (controlled_data,forecast_distributions,decide_from_bank,expected_score)
from external import prepare
from delayed_baselines import dormplus

HERE=Path(__file__).resolve().parent
NUMERIC=['per_seed.csv','distribution_fits.csv','phase_per_seed.csv','information_value.csv',
         'causal_timing.csv','first_seed_decisions.csv','first_seed_local_geometry.csv']


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def source_hashes():
    own={str(p.relative_to(HERE)):sha(p) for p in HERE.glob('*.py')}
    own['protocol.json']=sha(HERE/'protocol.json')
    parents={str(p.relative_to(ROOT)):sha(p) for v in ['v2','v3','v4','v5','v6','v7','v8']
             for p in (ROOT/v/'twinresolve').glob('*.py')}
    parents['physical_twin/twin.py']=sha(ROOT/'physical_twin/twin.py')
    parents['v9/external_data/tetouan_power_consumption.csv']=sha(ROOT/'v9/external_data/tetouan_power_consumption.csv')
    return {'source':own,'dependencies':parents}


def comparison(a,b,keys,family=''):
    a,b=a.sort_index(),b.sort_index();assert a.index.equals(b.index)
    d=(a-b).to_numpy();n=len(d);sd=float(d.std(ddof=1)) if n>1 else 0.
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
    pv=float(ttest_1samp(d,0).pvalue) if sd>1e-15 else 1. if abs(d.mean())<1e-12 else 0.
    wins,losses=int((d < -1e-12).sum()),int((d > 1e-12).sum())
    return dict(**keys,family=family,n_pairs=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),
                difference=float(d.mean()),relative_change_percent=float(100*d.mean()/b.mean()),
                ci95_low=float(d.mean()-half),ci95_high=float(d.mean()+half),p_t=pv,
                p_sign=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.,wins=wins,losses=losses,ties=n-wins-losses)


def holm(df):
    for p in ['p_t','p_sign']:
        df[p+'_holm']=np.nan
        for fam,g in df.groupby('family'):
            if not fam:continue
            ids=g.sort_values(p,kind='stable').index
            df.loc[ids,p+'_holm']=np.minimum(1,np.maximum.accumulate(df.loc[ids,p].to_numpy()*(len(ids)-np.arange(len(ids)))))
    return df


def summarize(out,cfg,elapsed):
    d=pd.read_csv(out/'per_seed.csv',keep_default_na=False)
    d['conditional_expected_score']=pd.to_numeric(d['conditional_expected_score'],errors='coerce')
    metric='mean_interval_score';rows=[]
    for scope,mask,family,pairs in [
        ('persistent_positive_controls',(d.track=='controlled')&(d.rho>0),'oracle_2',
         [('oracle_conditional_score','oracle_prior_score'),('oracle_conditional_score','gradient_gaussian')]),
        ('controlled_macro',d.track=='controlled','deployable_controlled_3',
         [('plugin_adaptive_bias_score','gradient_gaussian'),('plugin_adaptive_bias_score','fixed_support'),('plugin_adaptive_bias_score','dormplus_none')]),
        ('external_3zone_macro',d.track=='external','deployable_external_3',
         [('plugin_adaptive_bias_score','gradient_gaussian'),('plugin_adaptive_bias_score','fixed_support'),('plugin_adaptive_bias_score','dormplus_none')])]:
        g=d[mask]
        for candidate,ref in pairs:
            a=g[g.method==candidate].groupby('seed')[metric].mean()
            b=g[g.method==ref].groupby('seed')[metric].mean()
            if len(a):rows.append(comparison(a,b,{'scope':scope,'candidate':candidate,'reference':ref,'metric':metric},family))
    primary=holm(pd.DataFrame(rows))
    primary['practical_mean_improvement']=primary.relative_change_percent < -100*cfg['practical_improvement_fraction']
    primary.to_csv(out/'primary_comparisons.csv',index=False)
    comparisons=[]
    for (track,condition,scenario),g in d.groupby(['track','condition','scenario']):
        for candidate in ['plugin_prior_score','plugin_conditional_score','plugin_adaptive_bias_score','plugin_local_score',
                          'plugin_quantile_unrestricted','oracle_conditional_score','oracle_quantile_unrestricted']:
            a=g[g.method==candidate].set_index('seed')[metric]
            b=g[g.method=='gradient_gaussian'].set_index('seed')[metric]
            if len(a):comparisons.append(comparison(a,b,{'track':track,'condition':condition,'scenario':scenario,
                'candidate':candidate,'reference':'gradient_gaussian','metric':metric}))
    pd.DataFrame(comparisons).to_csv(out/'exploratory_comparisons.csv',index=False)
    agg=d.groupby(['track','condition','scenario','method'])[['mean_interval_score','coverage','mean_width','conditional_expected_score']].agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg.columns];agg.reset_index().to_csv(out/'aggregate.csv',index=False)
    summary={'status':'complete','seeds':sorted(map(int,d.seed.unique())),'n_performance_rows':len(d),'elapsed_seconds':elapsed,
             'independent_unit':'seed; 3 external zones are correlated repeated conditions, not new seed replicates',
             'external_target_unit':'source_power_units_unspecified_by_UCI','external_dataset_new':True,
             'oracle_access':'DGP parameters and arrived observations only; no realized latent state or future outcome',
             'shared_bank_information_note':'Prior estimator ignores early releases but shared expert bank can encode them; contrast is not a universal Blackwell information value theorem.',
             'signed_method':'local interpolation toward minimum plug-in expected interval score on same expert hull; not end-to-end dynamic-gradient training',
             'primary_families':primary.family.value_counts().to_dict(),
             'no_new_coverage_or_regret_guarantee':True,'all_release_paths_simulated':True}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path);parser.add_argument('--debug',action='store_true')
    parser.add_argument('--lock',action='store_true');parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();cfg=json.loads((HERE/'protocol.json').read_text());hashes=source_hashes()
    if args.lock:
        p=HERE/'protocol_lock.json';assert not p.exists()
        p.write_text(json.dumps({'created_utc':datetime.now(timezone.utc).isoformat(),**hashes},indent=2));print('locked');return
    assert args.output is not None
    if args.debug:
        cfg.update(controlled_calibration_n=100,controlled_test_n=160,external_calibration_n=100,external_test_n=100,
                   tail_minimum=20,tail_refit_period=32)
    else:
        lock=json.loads((HERE/'protocol_lock.json').read_text());assert lock['source']==hashes['source'] and lock['dependencies']==hashes['dependencies']
    out=args.output.resolve()
    if not args.resume:
        out.mkdir(parents=True,exist_ok=False)
        (out/'execution_lock.json').write_text(json.dumps(hashes,indent=2))
        (out/'protocol.json').write_text(json.dumps(cfg,indent=2))
    else:
        assert json.loads((out/'execution_lock.json').read_text())==hashes
        assert json.loads((out/'protocol.json').read_text())==cfg
    seeds=[cfg['debug_seed']] if args.debug else cfg['seeds']
    external=prepare(ROOT/'v9/external_data/tetouan_power_consumption.csv',cfg)
    (out/'external_metadata.json').write_text(json.dumps([z[-1] for z in external],indent=2))
    (out/'checkpoints').mkdir(exist_ok=True);started=time.perf_counter()
    for seed in seeds:
        cp=out/'checkpoints'/str(seed)
        if cp.exists():
            saved=json.loads((cp/'COMPLETE.json').read_text());assert saved['hashes']=={n:sha(cp/n) for n in NUMERIC}
            print('validated checkpoint',seed,flush=True);continue
        records={n:[] for n in NUMERIC}
        datasets=[]
        for rho in cfg['rhos']:
            cal,y,true=controlled_data(seed,rho,cfg)
            datasets.append(('controlled',f'rho_{rho:g}',rho,cal,y,1.,None,true))
        for name,cal,y,scale,centers,meta in external:datasets.append(('external',name,-1.,cal,y,scale,centers,None))
        for did,(track,condition,rho,cal,y,scale,centers,true) in enumerate(datasets):
            for scenario in cfg['scenarios']:
                keys={'seed':seed,'track':track,'condition':condition,'rho':rho,'scenario':scenario}
                cr,releases=v4.make_releases(cal,y,seed+cfg['revision_rng_offset']+did*10000,cfg,scenario)
                law=oracle.KnownLaw((1.,),(0.,),(1.,),scenario,len(y),cfg['shock_fraction'],cfg['release_bias']) if true else None
                parts=baseline.run_stream(cal,cr,y,releases,cfg,scale,centers,law,keep=False)
                oldbounds=parts[-1]
                for row in parts[0]:
                    assert max(row.get(k,0.) for k in ['ledger_error','drained_ledger_error','policy_ledger_error','issued_interval_error','jensen_violation'])<1e-7
                bank=np.stack([oldbounds[e] for e in cfg['experts']],axis=1)
                for optimistic in [False,True]:
                    db,dw=dormplus(bank,y,cfg['alpha'],cfg['release_lags'][-1],optimistic)
                    assert np.all(dw>=0) and np.allclose(dw.sum(1),1.)
                    oldbounds['dormplus_recent' if optimistic else 'dormplus_none']=db
                pred,fitlog,times=forecast_distributions(cal,cr,y,releases,cfg,true,scenario,
                    calibration_gap=cfg['external_calibration_gap'] if track=='external' else 0)
                new,diag=decide_from_bank(bank,oldbounds['gradient_gaussian'],pred,cfg,scale,centers)
                records['distribution_fits.csv'].append(keys|fitlog)
                assert max(z['predicted_score_change'] for z in diag)<1e-7
                assert max(z['optimizer_kkt_violation'] for z in diag)<1e-7
                joint=oldbounds|new
                truth=pred.get('oracle_conditional')
                for name,b in joint.items():
                    metric=v3._metrics(y,b,cfg['alpha'],scale,centers)
                    assert np.isfinite(b).all() and np.all(b[:,0]<=b[:,1])
                    assert metric['support_violation_rate']==0
                    ce=np.nan
                    if truth is not None:ce=np.mean([expected_score(*truth[t],b[t],cfg['alpha']) for t in range(len(y))])*scale
                    records['per_seed.csv'].append(keys|dict(method=name,**metric,conditional_expected_score=ce,
                        evaluation_only=('oracle' in name),different_action_class=('unrestricted' in name)))
                    for phase in [0,1]:
                        lo=phase*len(y)//2;hi=(phase+1)*len(y)//2
                        pm=v3._metrics(y[lo:hi],b[lo:hi],cfg['alpha'],scale,centers[lo:hi] if centers is not None else None)
                        records['phase_per_seed.csv'].append(keys|dict(method=name,phase=phase,**pm))
                if truth is not None:
                    for name in ['oracle_prior_score','oracle_conditional_score','oracle_quantile_unrestricted','gradient_gaussian','fixed_support']:
                        vals=[expected_score(*truth[t],joint[name][t],cfg['alpha']) for t in range(len(y))]
                        records['information_value.csv'].append(keys|dict(method=name,conditional_expected_score=float(np.mean(vals))))
                    if rho==0.:
                        np.testing.assert_array_equal(pred['oracle_conditional'],pred['oracle_prior'])
                        np.testing.assert_array_equal(new['oracle_conditional_score'],new['oracle_prior_score'])
                for stage in range(3):
                    first=1 if stage==0 else cfg['release_lags'][stage-1]
                    last=cfg['release_lags'][stage]-1
                    records['causal_timing.csv'].append(keys|dict(stage=stage,first_affected_offset=first,last_affected_offset=last,
                        old_target_maturity_offset=24,last_affected_target_maturity_offset=last+24,
                        actual_future_score_used_for_training=False,plugin_risk_uses_calibration_and_matured_data_only=True))
                if seed==seeds[0]:
                    records['first_seed_local_geometry.csv'].extend(keys|z for z in diag)
                    for name in ['gradient_gaussian','plugin_adaptive_bias_score','plugin_local_score']:
                        records['first_seed_decisions.csv'].extend(keys|dict(clock=t,method=name,lower=float(b[0]),upper=float(b[1])) for t,b in enumerate(joint[name]))
                print('Twin v9 case',seed,condition,scenario,'complete',flush=True)
        tmp=cp.with_name(cp.name+'.in_progress');tmp.mkdir(exist_ok=False)
        for name,rows in records.items():pd.DataFrame(rows).to_csv(tmp/name,index=False)
        (tmp/'COMPLETE.json').write_text(json.dumps({'seed':seed,'hashes':{n:sha(tmp/n) for n in NUMERIC}},indent=2));tmp.rename(cp)
    for name in NUMERIC:
        frames=[]
        for seed in seeds:
            p=out/'checkpoints'/str(seed)/name
            if p.stat().st_size>1:frames.append(pd.read_csv(p,keep_default_na=False))
        pd.concat(frames,ignore_index=True).to_csv(out/name,index=False) if frames else (out/name).write_text('')
    summarize(out,cfg,time.perf_counter()-started)


if __name__=='__main__':main()
