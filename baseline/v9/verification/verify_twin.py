"""Independent Twin v9 artifact verification. No runner statistic helpers imported.

Requires completed final and separate-process reproduction summaries. Writes only
the requested verification JSON outside the frozen source set. Distribution-fit
rho is a fitted parameter; generating rho is encoded in condition there.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

LAB = Path(__file__).resolve().parents[2]
TWIN = LAB / 'v9/twinresolve'
TEXT = {'track','condition','scenario','method','scope','candidate','reference','metric','family'}
BOOL = {'fit_success','evaluation_only','different_action_class','practical_mean_improvement',
        'actual_future_score_used_for_training','plugin_risk_uses_calibration_and_matured_data_only'}
KEY = ['seed','track','condition','scenario']
EXPECTED_CSV = {'per_seed.csv','phase_per_seed.csv','distribution_fits.csv','information_value.csv',
                'causal_timing.csv','first_seed_decisions.csv','first_seed_local_geometry.csv',
                'primary_comparisons.csv','exploratory_comparisons.csv','aggregate.csv'}


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bools(series):
    x = series.astype(str).str.lower()
    require(x.isin(['true','false']).all(), f'invalid boolean: {series.name}')
    return x.eq('true')


def close(actual, expected, label, errors=None):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    require(a.shape == b.shape, f'{label}: shape mismatch')
    require(np.isfinite(a).all() and np.isfinite(b).all(), f'{label}: nonfinite')
    delta = float(np.max(np.abs(a-b))) if a.size else 0.
    require(np.allclose(a,b,rtol=1e-11,atol=1e-11), f'{label}: discrepancy {delta}')
    if errors is not None:
        errors.append(delta)
    return delta


def unique(frame, keys, name):
    require(not frame.duplicated(keys).any(), f'{name}: duplicated grain {keys}')


def check_numeric(name, frame):
    checked = 0
    for col in frame:
        if col in TEXT:
            continue
        if col in BOOL:
            bools(frame[col])
            continue
        blank = frame[col].astype(str).eq('')
        if blank.any():
            allowed = ((name == 'per_seed.csv' and col == 'conditional_expected_score') or
                       (name == 'aggregate.csv' and col in ['conditional_expected_score_mean','conditional_expected_score_std']))
            require(allowed, f'{name}: undocumented missing numeric values in {col}')
            require(blank.equals(frame.track.eq('external')), f'{name}: missingness differs from external scope')
        z = pd.to_numeric(frame.loc[~blank,col], errors='raise').to_numpy(float)
        require(np.isfinite(z).all(), f'{name}: nonfinite numeric values in {col}')
        checked += len(z)
    return checked


def independent_statistics(candidate, reference):
    a, b = np.asarray(candidate,float), np.asarray(reference,float)
    d = a-b
    n = len(d)
    mu = float(math.fsum(map(float,d))/n)
    variance = math.fsum((float(x)-mu)**2 for x in d)/(n-1)
    sd = math.sqrt(variance)
    se = sd/math.sqrt(n)
    p = 2*float(student_t.sf(abs(mu)/se,n-1)) if sd > 1e-15 else (1. if abs(mu)<1e-12 else 0.)
    half = float(student_t.ppf(.975,n-1))*se
    wins, losses = int(np.count_nonzero(d < -1e-12)), int(np.count_nonzero(d > 1e-12))
    nonzero = wins+losses
    sign = min(1., 2*sum(math.comb(nonzero,j) for j in range(min(wins,losses)+1))/(2**nonzero)) if nonzero else 1.
    am, bm = math.fsum(map(float,a))/n, math.fsum(map(float,b))/n
    return dict(n_pairs=n,candidate_mean=am,reference_mean=bm,difference=mu,
                relative_change_percent=100*mu/bm,ci95_low=mu-half,ci95_high=mu+half,
                p_t=p,p_sign=sign,wins=wins,losses=losses,ties=n-nonzero)


def independent_holm(values):
    order = sorted(range(len(values)), key=lambda i: (values[i],i))
    adjusted = [0.]*len(values)
    for rank,index in enumerate(order):
        adjusted[index] = min(1.,max((len(values)-j)*values[order[j]] for j in range(rank+1)))
    return adjusted


def audit_power_contract(cfg, meta):
    # Import only the frozen external feature constructor. Statistics never import
    # runner helpers. The cutoff is checked against a separately written rule.
    spec = importlib.util.spec_from_file_location('twin_v9_external_feature_review', TWIN/'external.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(983115)
    n = 1050
    y = rng.normal(size=n)
    weather = rng.normal(size=(n,5))
    times = pd.Series(pd.date_range('2020-01-01',periods=n,freq='10min'))
    lag = cfg['release_lags'][-1]
    x,target,orig,cutoffs = module.features(y,weather,times,lag)
    require(orig[0] == 282, 'power feature warmup must begin at row 282')
    close(cutoffs,orig-6*lag+6,'power cutoff from last matured target')
    trials = sorted(set([0,1,7,len(orig)//2,len(orig)-1]))
    for j in trials:
        cutoff = int(orig[j]-6*lag+6)
        changed = y.copy()
        changed[cutoff:] += rng.normal(1000.,25.,size=n-cutoff)
        xx,_,oo,cc = module.features(changed,weather,times,lag)
        require(np.array_equal(oo,orig) and np.array_equal(cc,cutoffs),'power perturbation changed indexing')
        require(np.array_equal(xx[:j+1],x[:j+1]),'immature power affected issued features')
        allowed = y.copy()
        allowed[cutoff-1] += 1.
        xxx,_,_,_ = module.features(allowed,weather,times,lag)
        require(xxx[j,0] != x[j,0],'latest matured raw reading is not represented')
        close(target[j:j+1],np.array([np.mean(y[orig[j]:orig[j]+6])]),'hourly target interval')
    require(len(meta)==3 and {m['zone'] for m in meta} == {1,2,3},'external zone schema')
    for m in meta:
        require(m['maturity_purge_origins']==24,'external purge metadata')
        require('fully matured' in m['power_feature_contract'],'power metadata contract absent')
        require('immediately observable' in m['exogenous_feature_contract'],'exogenous contract absent')
        require(m['measured_targets'] and m['releases_simulated'],'measured/simulated distinction missing')
        require(m['test_origins']==cfg['external_test_n'],'external test length metadata')
        observed_origins=np.arange(144+6*(lag-1),m['rows']-5,6)
        require(len(observed_origins)==m['origins'],'external origin grid metadata')
        first_test_row=int(observed_origins[int(.7*len(observed_origins))])
        require(m['power_cutoff_first_test_exclusive']==first_test_row-6*lag+6,
                'actual first-test power cutoff metadata')
        gap=pd.Timestamp(m['test_start_time'])-pd.Timestamp(m['calibration_end_time'])
        require(gap==pd.Timedelta(hours=24,minutes=10),'calibration state gap differs from 24 forecasts')
    return {'power_prefix_perturbation_origins_checked':len(trials),
            'power_cutoff_exclusive':'origin_row - 6 * final_release_lag + 6',
            'first_feature_origin_row':282,'external_calibration_gap':24,
            'gap_verification_scope':'protocol, source lock, fit log, and timestamps; this artifact verifier does not reconstruct the whole state filter',
            'calendar_weather_immediate_channel_explicit':True,
            'controlled_initial_information':'complete calibration granted at test start; not continuous-operation lag24 initialization'}


def verify(results, reproduction):
    require((results/'summary.json').exists() and (reproduction/'summary.json').exists(),
            'both completed summary.json files are required before verification')
    cfg = json.loads((TWIN/'protocol.json').read_text())
    lock = json.loads((TWIN/'protocol_lock.json').read_text())
    require(len(cfg['seeds'])==16 and len(set(cfg['seeds']))==16,'expected 16 independent RNG seeds')
    require(cfg['debug_seed'] not in cfg['seeds'],'debug seed leaked into final')
    require(cfg['release_lags']==[2,8,24] and cfg['external_calibration_gap']==24,'frozen maturity contract')
    live_source = {p.name:digest(p) for p in TWIN.glob('*.py')}
    live_source['protocol.json'] = digest(TWIN/'protocol.json')
    require(live_source==lock['source'],'frozen source or protocol differs')
    dependency_checks = {rel:digest(LAB/rel)==sha for rel,sha in lock['dependencies'].items()}
    require(all(dependency_checks.values()),'frozen dependency differs')
    execution_expected = {k:lock[k] for k in ['source','dependencies']}
    for root in [results,reproduction]:
        summary = json.loads((root/'summary.json').read_text())
        require(summary['status']=='complete','summary status not complete')
        require(summary['seeds']==sorted(cfg['seeds']),'summary seed set differs')
        require(json.loads((root/'execution_lock.json').read_text())==execution_expected,'execution source lock differs')
        require(json.loads((root/'protocol.json').read_text())==cfg,'execution protocol differs')
    files = {p.name:p for p in results.glob('*.csv')}
    other = {p.name:p for p in reproduction.glob('*.csv')}
    require(set(files)==set(other)==EXPECTED_CSV,'actual CSV sets differ or incomplete')
    byte_checks = {name:digest(p)==digest(other[name]) for name,p in sorted(files.items())}
    require(all(byte_checks.values()),'CSV reproduction differs')
    metadata_equal = digest(results/'external_metadata.json')==digest(reproduction/'external_metadata.json')
    require(metadata_equal,'external metadata reproduction differs')
    frames = {n:pd.read_csv(p,keep_default_na=False) for n,p in files.items()}
    checked_numeric = sum(check_numeric(n,d) for n,d in frames.items())
    seedset=set(cfg['seeds'])
    expected_cases = {('controlled',f'rho_{rho:g}',scenario) for rho in cfg['rhos'] for scenario in cfg['scenarios']}
    expected_cases |= {('external',f'tetouan_zone{zone}',scenario) for zone in [1,2,3] for scenario in cfg['scenarios']}
    require(len(expected_cases)==12,'expected 12 conditions')
    for name,frame in frames.items():
        if 'seed' not in frame:
            continue
        allowed_seeds={cfg['seeds'][0]} if name.startswith('first_seed_') else seedset
        require(set(frame.seed)==allowed_seeds,f'{name}: seed grid differs')
        allowed_cases={c for c in expected_cases if c[0]=='controlled'} if name=='information_value.csv' else expected_cases
        for seed,g in frame.groupby('seed'):
            seen=set(g[['track','condition','scenario']].itertuples(index=False,name=None))
            require(seen==allowed_cases,f'{name}: condition grid differs within seed {seed}')
    common_methods=set(cfg['experts'])|{'mix_uniform','gradient_matured','gradient_gaussian','gradient_endpoint',
        'gradient_arrival','dormplus_none','dormplus_recent','plugin_prior_score','plugin_conditional_score',
        'plugin_adaptive_bias_score','plugin_local_score','plugin_quantile_unrestricted'}
    control_only={'gradient_prior_oracle','gradient_conditional_oracle','oracle_prior_score',
                  'oracle_conditional_score','oracle_quantile_unrestricted'}
    d=frames['per_seed.csv'];unique(d,KEY+['method'],'per_seed')
    require(set(d.seed)==seedset,'performance seed set')
    for seed,g in d.groupby('seed'):
        require(set(g[['track','condition','scenario']].itertuples(index=False,name=None))==expected_cases,'case grid incomplete')
    for (seed,track,condition,scenario),g in d.groupby(KEY):
        require(set(g.method)==common_methods|(control_only if track=='controlled' else set()),'method set incomplete')
        require(g.n_test.eq(cfg['controlled_test_n'] if track=='controlled' else cfg['external_test_n']).all(),'test sample count')
        rho=float(condition.removeprefix('rho_')) if track=='controlled' else -1.
        close(g.rho.to_numpy(),np.repeat(rho,len(g)),'performance generating rho')
    close(d.coverage+d.lower_miss_rate+d.upper_miss_rate,np.ones(len(d)),'coverage partition')
    close(d.coverage_error_abs,np.abs(d.lower_miss_rate+d.upper_miss_rate-cfg['alpha']),'coverage error')
    require(d.support_violation_rate.eq(0).all(),'support violation')
    require((d.mean_width>=0).all() and (d.mean_interval_score>=d.mean_width-1e-10).all(),'interval score/width relationship')
    require(bools(d.evaluation_only).equals(d.method.str.contains('oracle')),'oracle labeling')
    require(bools(d.different_action_class).equals(d.method.str.contains('unrestricted')),'action-class labeling')
    phase=frames['phase_per_seed.csv'];unique(phase,KEY+['method','phase'],'phase')
    require(set(phase.phase)=={0,1} and len(phase)==2*len(d),'phase completeness')
    phase_metrics=['coverage','lower_miss_rate','upper_miss_rate','mean_width','mean_interval_score']
    pm=phase.groupby(KEY+['method'])[phase_metrics].mean().sort_index()
    fm=d.set_index(KEY+['method'])[phase_metrics].sort_index()
    require(pm.index.equals(fm.index),'phase/full grains differ')
    phase_discrepancy=close(pm.to_numpy(),fm.to_numpy(),'phase mean recovers full metrics')
    fits=frames['distribution_fits.csv'];unique(fits,KEY,'distribution fits')
    require(len(fits)==16*12 and set(fits.seed)==seedset,'distribution fit counts')
    require(fits.loc[fits.track=='external','calibration_gap'].eq(24).all(),'external gap not propagated')
    require(fits.loc[fits.track=='controlled','calibration_gap'].eq(0).all(),'controlled initial condition changed')
    require(fits.rho.between(0,.995+1e-14).all(),'fitted rho outside model family')
    require((fits[['innovation','outcome_noise','release_variance_1','release_variance_2']]>0).all().all(),'nonpositive fit variance')
    require((fits.fit_objective<=fits.initial_objective+1e-8).all(),'accepted fit worsens initial objective')
    for track,group in fits.groupby('track'):
        require(group.calibration_n.eq(cfg['controlled_calibration_n'] if track=='controlled' else cfg['external_calibration_n']).all(),'fit calibration count')
    timing=frames['causal_timing.csv'];unique(timing,KEY+['stage'],'timing')
    require(len(timing)==16*12*3,'timing row count')
    require(set(timing.stage)=={0,1,2},'timing release-stage set')
    require(not bools(timing.actual_future_score_used_for_training).any(),'future truth training flag')
    require(bools(timing.plugin_risk_uses_calibration_and_matured_data_only).all(),'maturity flag')
    for stage,g in timing.groupby('stage'):
        first=1 if stage==0 else cfg['release_lags'][int(stage)-1]
        last=cfg['release_lags'][int(stage)]-1
        require(g.first_affected_offset.eq(first).all() and g.last_affected_offset.eq(last).all(),'stage support window')
        require(g.old_target_maturity_offset.eq(24).all() and g.last_affected_target_maturity_offset.eq(last+24).all(),'stage supervision maturity')
    info=frames['information_value.csv'];unique(info,KEY+['method'],'information value')
    require(len(info)==16*6*5 and info.track.eq('controlled').all(),'information-value scope')
    info_join=info.merge(d[KEY+['method','conditional_expected_score']],on=KEY+['method'],validate='one_to_one',suffixes=('_info','_performance'))
    require(len(info_join)==len(info),'information-value rows missing from performance table')
    close(pd.to_numeric(info_join.conditional_expected_score_info),pd.to_numeric(info_join.conditional_expected_score_performance),'expected-risk reporting')
    first=frames['first_seed_decisions.csv'];geo=frames['first_seed_local_geometry.csv']
    unique(first,KEY+['clock','method'],'first decisions');unique(geo,KEY+['clock'],'first geometry')
    require(set(first.seed)==set(geo.seed)=={cfg['seeds'][0]},'first-seed diagnostic scope')
    expected_clocks=6*cfg['controlled_test_n']+6*cfg['external_test_n']
    require(len(first)==3*expected_clocks and len(geo)==expected_clocks,'first-seed diagnostic counts')
    for (track,condition,scenario),g in geo.groupby(['track','condition','scenario']):
        total=cfg['controlled_test_n'] if track=='controlled' else cfg['external_test_n']
        require(set(g.clock)==set(range(total)),'geometry decision clock grid')
    for (track,condition,scenario,method),g in first.groupby(['track','condition','scenario','method']):
        total=cfg['controlled_test_n'] if track=='controlled' else cfg['external_test_n']
        require(set(g.clock)==set(range(total)),'issued decision clock grid')
    require((first.lower<=first.upper).all(),'inverted issued interval')
    require((geo.predicted_score_change<1e-7).all() and (geo.optimizer_kkt_violation<1e-7).all(),'optimizer/local descent check')
    piv=first.set_index(KEY+['clock','method'])[['lower','upper']].unstack('method')
    local_discrepancy=0.
    for side in ['lower','upper']:
        q=piv[side]
        expected=q.gradient_gaussian+cfg['local_step']*(q.plugin_adaptive_bias_score-q.gradient_gaussian)
        local_discrepancy=max(local_discrepancy,close(q.plugin_local_score.to_numpy(),expected.to_numpy(),'local interpolation'))
    primary=frames['primary_comparisons.csv']
    unique(primary,['family','candidate','reference'],'primary')
    require(len(primary)==8,'eight primary comparisons required')
    specs=[('oracle_2','persistent_positive_controls',(d.track=='controlled')&(d.rho>0),
            'oracle_conditional_score',['oracle_prior_score','gradient_gaussian']),
           ('deployable_controlled_3','controlled_macro',d.track=='controlled',
            'plugin_adaptive_bias_score',['gradient_gaussian','fixed_support','dormplus_none']),
           ('deployable_external_3','external_3zone_macro',d.track=='external',
            'plugin_adaptive_bias_score',['gradient_gaussian','fixed_support','dormplus_none'])]
    expected_primary={(fam,cand,ref) for fam,_,_,cand,refs in specs for ref in refs}
    require(set(primary[['family','candidate','reference']].itertuples(index=False,name=None))==expected_primary,'primary family definition differs')
    errors=[];recomputed={};family_sizes={}
    for family,scope,mask,candidate,refs in specs:
        selected=d[mask]
        macro=selected.groupby(['seed','method']).mean_interval_score.mean().unstack('method').sort_index()
        require(set(macro.index)==seedset,'primary independent unit differs')
        records=[]
        for reference in refs:
            row=primary[(primary.family==family)&(primary.candidate==candidate)&(primary.reference==reference)].iloc[0]
            require(row.scope==scope and row.metric=='mean_interval_score','primary scope/metric differs')
            computed=independent_statistics(macro[candidate],macro[reference])
            for key,value in computed.items():
                close(np.array([float(row[key])]),np.array([value]),f'{family}/{reference}/{key}',errors)
            require(bool(bools(pd.Series([row.practical_mean_improvement])).iloc[0])==(computed['relative_change_percent'] < -100*cfg['practical_improvement_fraction']),'practical point-estimate flag')
            records.append((row,computed))
            recomputed[f'{family}:{candidate}:{reference}']=computed
        for source_col,output_col in [('p_t','p_t_holm'),('p_sign','p_sign_holm')]:
            adjusted=independent_holm([r[1][source_col] for r in records])
            close(np.array([float(r[0][output_col]) for r in records]),np.array(adjusted),family+'/'+output_col,errors)
            for (_,computed),value in zip(records,adjusted):
                computed[output_col]=float(value)
        family_sizes[family]=len(records)
    aggregate=frames['aggregate.csv'];unique(aggregate,['track','condition','scenario','method'],'aggregate')
    require(len(aggregate)==len(d)//16,'aggregate grain count')
    exploratory=frames['exploratory_comparisons.csv']
    unique(exploratory,['track','condition','scenario','candidate','reference'],'exploratory')
    require(len(exploratory)==72 and exploratory.n_pairs.eq(16).all(),'exploratory completeness')
    checkpoint_records=0
    for root in [results,reproduction]:
        dirs={p.name for p in (root/'checkpoints').iterdir() if p.is_dir()}
        require(dirs==set(map(str,cfg['seeds'])),'checkpoint set incomplete or has unfinished seed')
        for seed in cfg['seeds']:
            folder=root/'checkpoints'/str(seed)
            completion=json.loads((folder/'COMPLETE.json').read_text())
            require(completion['seed']==seed,'checkpoint seed identity')
            require(all(digest(folder/name)==expected for name,expected in completion['hashes'].items()),'checkpoint hash mismatch')
            require(len(completion['hashes'])==7,'checkpoint output schema differs')
            checkpoint_records+=len(completion['hashes'])
    meta=json.loads((results/'external_metadata.json').read_text())
    contracts=audit_power_contract(cfg,meta)
    return {'status':'pass','verified_utc':datetime.now(timezone.utc).isoformat(),
            'verifier_path':str(Path(__file__).resolve()),'verifier_sha256':digest(Path(__file__).resolve()),
            'results':str(results),'reproduction':str(reproduction),
            'byte_identical_csv_count':len(byte_checks),'byte_identical_csv':byte_checks,
            'external_metadata_byte_identical':metadata_equal,'csv_sha256':{n:digest(p) for n,p in sorted(files.items())},
            'execution_locks_and_protocols_equal':True,'frozen_source_hashes':live_source,
            'frozen_dependencies_unchanged':dependency_checks,'checked_checkpoint_csv_hashes':checkpoint_records,
            'independent_seeds':16,'condition_count_per_seed':12,'row_counts':{n:len(f) for n,f in sorted(frames.items())},
            'numeric_values_checked':checked_numeric,'finite_numeric_values':True,
            'documented_missingness':'conditional_expected_score and its aggregate are blank for external data only',
            'primary_comparisons_independently_recomputed':8,'primary_family_sizes':family_sizes,
            'maximum_statistical_discrepancy':max(errors),'primary_recalculation':recomputed,
            'statistics_implementation':'direct paired t statistic and Student t tail; exact combinatorial two-sided sign probability; family-wise Holm recomputed without runner imports',
            'phase_average_maximum_discrepancy':phase_discrepancy,'local_interpolation_maximum_discrepancy':local_discrepancy,
            'distribution_fit_unsuccessful_optimizer_status_count':int((~bools(fits.fit_success)).sum()),
            'distribution_fits_rho_schema':'rho is fitted rho; generating controlled rho is encoded in condition; per_seed rho remains generating rho',
            'maturity_contract':contracts,
            'remaining_interpretation_limits':['External release paths are simulated on one fixed measured time segment; zones are dependent repeated conditions.',
                'A shared expert bank can encode releases even for the prior-only future filter.',
                'Plug-in expected-score descent is not a realized-score or coverage guarantee.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=TWIN/'results')
    parser.add_argument('--reproduction',type=Path,default=TWIN/'reproduction')
    parser.add_argument('--output',type=Path,default=TWIN/'VERIFICATION.json')
    args=parser.parse_args()
    report=verify(args.results.resolve(),args.reproduction.resolve())
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:report[k] for k in ['status','byte_identical_csv_count','primary_comparisons_independently_recomputed',
        'maximum_statistical_discrepancy','row_counts']},ensure_ascii=False))
