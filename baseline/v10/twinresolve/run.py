from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import argparse,hashlib,json,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from scipy.stats import t,ttest_1samp,binomtest
from bridge import ROOT,future9,v4
from core import (fit_latent,fit_ar1,distributions,historical_errors,reduced_legacy,
    dormplus_missing,decisions,apply_calibration,metrics)
from data import prepare_tetouan,prepare_household,load_tracks

HERE=Path(__file__).resolve().parent
NUMERIC=['per_seed.csv','phase_per_seed.csv','distribution_fits.csv','diagnostics.csv','development_grid.csv']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def hashes():
    own={p.name:sha(p) for p in HERE.glob('*.py')}
    own.update({n:sha(HERE/n) for n in ['protocol.json','selected_parameters.json'] if (HERE/n).exists()})
    deps={str(p.relative_to(ROOT)):sha(p) for v in range(2,10) for p in (ROOT/f'v{v}/twinresolve').glob('*.py')}
    deps['physical_twin/twin.py']=sha(ROOT/'physical_twin/twin.py')
    data={str(p.relative_to(HERE)):sha(p) for d in ['prepared_development','prepared_final']
          for p in (HERE/d).glob('*') if p.is_file()}
    cfg=json.loads((HERE/'protocol.json').read_text())
    deps[cfg['household_source_relative']]=sha(ROOT/cfg['household_source_relative'])
    deps['v9/external_data/tetouan_power_consumption.csv']=sha(ROOT/'v9/external_data/tetouan_power_consumption.csv')
    return dict(source=own,dependencies=deps,prepared_inputs=data)

def compare(a,b,scope,candidate,reference,cfg,family):
    a,b=a.sort_index(),b.sort_index();assert a.index.equals(b.index)
    d=(a-b).to_numpy();n=len(d);sd=float(d.std(ddof=1)) if n>1 else np.nan
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else np.nan
    wins=int((d<-1e-12).sum());losses=int((d>1e-12).sum())
    p=float(ttest_1samp(d,0).pvalue) if n>1 and sd>1e-15 else 1. if abs(d.mean())<1e-12 else 0.
    margin=(a-(1-cfg['practical_improvement_fraction'])*b).to_numpy()
    mh=float(t.ppf(1-.05/(2*len(cfg['primary_pairs'])),n-1)*margin.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan
    return dict(scope=scope,family=family,candidate=candidate,reference=reference,n_pairs=n,
        candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=float(d.mean()),
        relative_change_percent=float(100*d.mean()/b.mean()),ci95_low=float(d.mean()-half),ci95_high=float(d.mean()+half),
        p_t=p,p_sign=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.,wins=wins,losses=losses,ties=n-wins-losses,
        practical_fraction=cfg['practical_improvement_fraction'],practical_contrast_mean=float(margin.mean()),
        practical_simultaneous95_low=float(margin.mean()-mh),practical_simultaneous95_high=float(margin.mean()+mh),
        practical_confirmed=bool(margin.mean()+mh<0))

def holm(df):
    for p in ['p_t','p_sign']:
        df[p+'_holm']=np.nan
        for _,g in df.groupby('family'):
            ids=g.sort_values(p,kind='stable').index
            df.loc[ids,p+'_holm']=np.minimum(1,np.maximum.accumulate(df.loc[ids,p].to_numpy()*(len(ids)-np.arange(len(ids)))))
    return df

def summarize(out,cfg,elapsed):
    d=pd.read_csv(out/'per_seed.csv');rows=[]
    for track,g in d.groupby('track'):
        for candidate,reference in cfg['primary_pairs']:
            a=g[g.method==candidate].groupby('seed').mean_interval_score.mean()
            b=g[g.method==reference].groupby('seed').mean_interval_score.mean()
            rows.append(compare(a,b,track,candidate,reference,cfg,track+'_4'))
    primary=holm(pd.DataFrame(rows));primary.to_csv(out/'primary_comparisons.csv',index=False)
    agg=d.groupby(['track','condition','scenario','method'])[['mean_interval_score','coverage','coverage_error_abs','mean_width','lower_miss_rate','upper_miss_rate']].agg(['mean','std'])
    agg.columns=['_'.join(c) for c in agg];agg.reset_index().to_csv(out/'aggregate.csv',index=False)
    summary=dict(status='complete',seeds=sorted(map(int,d.seed.unique())),elapsed_seconds=elapsed,n_performance_rows=len(d),
        primary_families=primary.family.value_counts().to_dict(),all_release_paths_simulated=True,formal_coverage_guarantee=False,
        independent_unit='simulation/release seed; external inference conditional on fixed one-household targets/base model',
        external_generalization='two predeclared seasons/years in one household; not two independent locations',
        selected_parameters=json.loads((HERE/'selected_parameters.json').read_text()) if (HERE/'selected_parameters.json').exists() else None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

def select_development(out,cfg):
    grid=pd.read_csv(out/'development_grid.csv');base=pd.read_csv(out/'per_seed.csv')
    phases=pd.read_csv(out/'phase_per_seed.csv')
    key=['seed','track','condition','scenario']
    direct=base[base.method=='ar1_direct'].set_index(key)
    fixed=base[base.method=='fixed_support'].set_index(key).mean_interval_score
    early=phases[(phases.method=='ar1_direct')&(phases.phase=='first_half')].set_index(key)
    reports=[]
    for (strength,step),g in grid.groupby(['strength','step']):
        gg=g.set_index(key);norm=gg.mean_interval_score/fixed.loc[gg.index]
        earlynorm=gg.first_half_score/fixed.loc[gg.index]
        basenorm=early.loc[gg.index].mean_interval_score/fixed.loc[gg.index]
        tracks=[]
        for track in sorted(g.track.unique()):
            mask=gg.index.get_level_values('track')==track
            cov=float(gg.coverage_error_abs.iloc[mask].mean());basecov=float(direct.loc[gg.index].coverage_error_abs.iloc[mask].mean())
            es=float(earlynorm.iloc[mask].mean());eb=float(basenorm.iloc[mask].mean())
            tracks.append(dict(track=track,normalized_score=float(norm.iloc[mask].mean()),coverage_error=cov,
                reference_coverage_error=basecov,first_half_normalized_score=es,reference_first_half_normalized_score=eb,
                feasible=bool(cov<=basecov+.005+1e-12 and es<=1.01*eb+1e-12)))
        reports.append(dict(strength=float(strength),step=float(step),
            objective=float(np.mean([r['normalized_score'] for r in tracks])),feasible=all(r['feasible'] for r in tracks),tracks=tracks))
    allowed=[r for r in reports if r['feasible']]
    selected=min(allowed,key=lambda r:(r['objective'],r['strength'],-r['step'])) if allowed else dict(strength=0.,step=1.,objective=None,feasible=False)
    payload=dict(created_utc=datetime.now(timezone.utc).isoformat(),strength=selected['strength'],step=selected['step'],
        selection_feasible=selected['feasible'],objective=selected['objective'],development_seeds=cfg['development_seeds'],
        rule=cfg['development_selection'],grid=reports,development_result_sha256=sha(out/'development_grid.csv'),
        nominal_coverage=1-cfg['alpha'],no_formal_coverage_guarantee=True)
    (HERE/'selected_parameters.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('selected_parameters',json.dumps({k:payload[k] for k in ['strength','step','selection_feasible','objective']}),flush=True)

def cases(seed,cfg,external,development=False,debug=False):
    result=[]
    for rho in cfg['rhos']:
        c=cfg.copy();c['controlled_test_n']=(80 if debug else cfg['controlled_test_n'])+cfg['warmup_origins']
        if debug:c['controlled_calibration_n']=200
        cal,y,true=future9.controlled_data(seed,rho,c)
        result.append(dict(track='controlled',condition=f'rho_{rho:g}',rho=rho,cal=cal,y=y,scale=1.,centers=None,
            meta=dict(track='controlled',condition=f'rho_{rho:g}',true_rho=rho,true_innovation=true.innovation,true_outcome_noise=true.outcome_noise)))
    for case in external:
        item=case.copy();item.update(track='development_external' if development else 'external',rho=-1.)
        if debug:
            item['y']=item['y'][:104];item['centers']=item['centers'][:104]
        result.append(item)
    return result

def run(out,cfg,seeds,development=False,debug=False,reproduce=False):
    if out.exists():raise FileExistsError(str(out))
    out.mkdir(parents=True);(out/'checkpoints').mkdir()
    lock=hashes();(out/'execution_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    external=load_tracks(HERE/('prepared_development' if development or debug else 'prepared_final'))
    if debug:external=external[:1]
    (out/'external_metadata.json').write_text(json.dumps([z['meta'] for z in external],indent=2)+'\n')
    selected={'strength':0.,'step':1.} if development or debug else json.loads((HERE/'selected_parameters.json').read_text())
    started=time.perf_counter()
    for seed in seeds:
        records={name:[] for name in NUMERIC};first_decisions=[];first_state=[]
        for did,case in enumerate(cases(seed,cfg,external,development or debug,debug)):
            cal,y,scale,centers=case['cal'],case['y'],case['scale'],case['centers'];warm=cfg['warmup_origins']
            params={};fitlogs=[]
            for name,fit in [('latent',lambda z:fit_latent(z,cfg['latent_maxiter'])),('ar1',fit_ar1)]:
                params[name],log=fit(cal);fitlogs.append(log)
            historical=None
            for scenario in cfg['scenarios']:
                keys=dict(seed=seed,track=case['track'],condition=case['condition'],rho=case['rho'],scenario=scenario)
                cr,releases=v4.make_releases(cal,y,seed+cfg['revision_rng_offset']+did*10000,cfg,'independent')
                if scenario=='release_bias_shift':releases[warm+(len(y)-warm)//2:]+=cfg['release_bias']
                if historical is None:historical,histlogs=historical_errors(cal,cr,cfg)
                pred,_,timing=distributions(cal,cr,y,releases,cfg,params)
                bank,old,ledger=reduced_legacy(cal,cr,y,releases,cfg,scale,centers)
                db,dw=dormplus_missing(bank,y,cfg['alpha'],24);old['dormplus_none']=db
                new,diag=decisions(bank,old['gradient_gaussian'],pred,historical,y,cfg,scale,centers)
                selected_bounds=apply_calibration(new,old['gradient_gaussian'],selected['strength'],selected['step'])
                bounds={k:old[k] for k in ['fixed_support','gradient_gaussian','dormplus_none']}|new|selected_bounds
                assert max(ledger['ledger_error'],ledger['policy_ledger_error'],ledger['weight_sum_error'])<1e-7
                assert max(z['kkt_violation'] for z in diag)<1e-7
                assert max(z['expected_score_change'] for z in diag)<1e-7
                assert all(t-i==lag for t,i,st,lag in timing)
                records['diagnostics.csv'].append(keys|ledger|dict(max_kkt_violation=max(z['kkt_violation'] for z in diag),
                    max_expected_score_change=max(z['expected_score_change'] for z in diag),arrival_events=len(timing),
                    future_target_training_violations=0,calibration_rows_latent=len(historical['latent']),calibration_rows_ar1=len(historical['ar1']),
                    warmup_origins=warm,stream_origins=len(y)))
                for log in fitlogs:records['distribution_fits.csv'].append(keys|dict(fit_role='full_matured_calibration',**log))
                for log in histlogs:records['distribution_fits.csv'].append(keys|dict(fit_role='historical_split_fit',**log))
                scored_y=y[warm:];scored_centers=centers[warm:] if centers is not None else None
                n=len(scored_y);phase_slices={'first_24':(0,min(24,n)),'first_120':(0,min(120,n)),
                    'first_half':(0,n//2),'second_half':(n//2,n)}
                for name,b in bounds.items():
                    assert np.isfinite(b).all() and np.all(b[:,0]<=b[:,1])
                    bb=b[warm:];metric=metrics(scored_y,bb,cfg['alpha'],scale,scored_centers)
                    assert metric['support_violation_rate']==0
                    records['per_seed.csv'].append(keys|dict(method=name,**metric))
                    for phase,(lo,hi) in phase_slices.items():
                        pm=metrics(scored_y[lo:hi],bb[lo:hi],cfg['alpha'],scale,scored_centers[lo:hi] if scored_centers is not None else None)
                        records['phase_per_seed.csv'].append(keys|dict(method=name,phase=phase,**pm))
                    if seed==seeds[0] and name in ['gradient_gaussian','latent_hull','latent_direct','ar1_direct','ar1_calibrated','ar1_guarded']:
                        first_decisions.extend(keys|dict(clock=t,method=name,lower=float(z[0]),upper=float(z[1]),
                            target=float(scored_y[t]),scale=scale,center=float(scored_centers[t]) if scored_centers is not None else 0.) for t,z in enumerate(bb))
                if development:
                    for strength in cfg['calibration_strength_grid']:
                        for step in cfg['guard_step_grid']:
                            bb=apply_calibration(new,old['gradient_gaussian'],strength,step)['ar1_guarded'][warm:]
                            mm=metrics(scored_y,bb,cfg['alpha'],scale,scored_centers)
                            early=metrics(scored_y[:n//2],bb[:n//2],cfg['alpha'],scale,scored_centers[:n//2] if scored_centers is not None else None)
                            records['development_grid.csv'].append(keys|dict(strength=strength,step=step,**mm,first_half_score=early['mean_interval_score']))
                if seed==seeds[0]:
                    for name,dist in pred.items():
                        first_state.extend(keys|dict(clock=t,model=name,mean=float(z[0]),sd=float(z[1])) for t,z in enumerate(dist[warm:]))
                print('Twin v10 case',seed,case['condition'],scenario,'complete',flush=True)
        cp=out/'checkpoints'/str(seed);cp.mkdir()
        for name,rows in records.items():pd.DataFrame(rows).to_csv(cp/name,index=False)
        if first_decisions:pd.DataFrame(first_decisions).to_csv(cp/'first_seed_decisions.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        if first_state:pd.DataFrame(first_state).to_csv(cp/'first_seed_states.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        (cp/'COMPLETE.json').write_text(json.dumps(dict(seed=seed,hashes={name:sha(cp/name) for name in NUMERIC}),indent=2)+'\n')
    for name in NUMERIC:
        frames=[pd.read_csv(out/'checkpoints'/str(seed)/name) for seed in seeds if (out/'checkpoints'/str(seed)/name).stat().st_size>1]
        pd.concat(frames,ignore_index=True).to_csv(out/name,index=False) if frames else (out/name).write_text('')
    summarize(out,cfg,time.perf_counter()-started)
    if development:select_development(out,cfg)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','develop','debug','lock','final','reproduce']);p.add_argument('--output',type=Path)
    args=p.parse_args();cfg=json.loads((HERE/'protocol.json').read_text())
    if args.action=='prepare':
        prepare_tetouan(cfg,HERE/'prepared_development');prepare_household(cfg,HERE/'prepared_final')
        print('prepared development and predeclared final blocks without final scoring');return
    if args.action=='lock':
        assert (HERE/'selected_parameters.json').exists();path=HERE/'protocol_lock.json';assert not path.exists()
        path.write_text(json.dumps(dict(created_utc=datetime.now(timezone.utc).isoformat(),**hashes()),indent=2)+'\n')
        print('source/protocol/selected parameters/prepared base models locked');return
    if args.action in ['final','reproduce']:
        lock=json.loads((HERE/'protocol_lock.json').read_text());now=hashes()
        assert all(lock[k]==now[k] for k in now),'locked sources, parameters, or inputs changed'
    out=args.output or HERE/({'develop':'development','debug':'debug_99965001','final':'results','reproduce':'reproduction'}[args.action])
    seeds=cfg['development_seeds'] if args.action=='develop' else [cfg['debug_seed']] if args.action=='debug' else cfg['seeds'][:1] if args.action=='reproduce' else cfg['seeds']
    run(out,cfg,seeds,development=args.action=='develop',debug=args.action=='debug',reproduce=args.action=='reproduce')

if __name__=='__main__':main()
