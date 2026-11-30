#!/usr/bin/env python3
"""Independent v15 integration audit; no experiment/model/verifier imports.

Read saved cell losses, independently reconstruct all 18 seed-level primary
contrasts and seven Holm families, check unchanged gates, source locks and the
prior evidence snapshot. Never regenerate a sample or write a project file.
"""
from __future__ import annotations
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]
PROJECTS={'device':'deviceguard_sense','market':'marketforge_qtr_energy',
          'signal':'signalforge_qx_acquire','physical':'physicaltwin_audit','twin':'twinresolve_interval'}


def require(value,message):
    if not bool(value):raise AssertionError(message)


class Inputs:
    def __init__(self):self.hashes={};self.stamps={}
    def sha(self,path):
        path=Path(path).resolve()
        require(path.is_file(),'Missing file: '+str(path))
        if path not in self.hashes:
            before=path.stat();h=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
            after=path.stat()
            require((before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Input changed while hashing')
            self.hashes[path]=h.hexdigest();self.stamps[path]=(after.st_size,after.st_mtime_ns)
        return self.hashes[path]
    def read(self,path):self.sha(path);return json.loads(Path(path).read_text(encoding='utf-8'))
    def csv(self,path,**kwargs):self.sha(path);return pd.read_csv(path,**kwargs)
    def mapping(self,base,mapping):
        require(bool(mapping),'Empty file lock')
        for name,digest in mapping.items():
            path=Path(base)/str(name).replace('\\','/')
            require(self.sha(path)==digest,'Digest mismatch: '+str(path))
        return len(mapping)
    def unchanged(self):
        for p,before in self.stamps.items():
            s=p.stat();require((s.st_size,s.st_mtime_ns)==before,'Read-only input changed: '+str(p))


def equal_number(a,b,label,probability=False):
    a,b=float(a),float(b)
    atol,rtol=(1e-300,2e-7) if probability and max(abs(a),abs(b))<1e-12 else (2e-12,2e-9)
    require(np.isfinite(a) and np.isfinite(b) and np.isclose(a,b,atol=atol,rtol=rtol),f'{label}: {a} != {b}')


def grid(frame,grain,expected_seeds,expected_per_seed=None):
    require(not frame.duplicated(grain).any(),'Duplicate independent/cell record: '+str(grain))
    require(sorted(frame.seed.unique())==sorted(expected_seeds),'Unexpected or missing seed')
    if expected_per_seed is not None:
        require(frame.groupby('seed').size().eq(expected_per_seed).all(),'Missing or extra registered cells')


def cartesian(frame,levels):
    columns=list(levels)
    expected=set(itertools.product(*(levels[k] for k in columns)))
    actual=set(map(tuple,frame[columns].itertuples(index=False,name=None)))
    require(actual==expected,'Registered cell identities differ: '+str(columns)+f'; missing={len(expected-actual)}, extra={len(actual-expected)}')
    require(len(frame)==len(expected),'Duplicate registered Cartesian cells')


def paired(project,scope,table,candidate,reference,family,expected,saved,tie_tolerance=1e-12):
    require(sorted(table.index.tolist())==sorted(expected),'Primary sample identity differs from registry')
    a=table[candidate].to_numpy(float);b=table[reference].to_numpy(float);d=a-b;n=len(d)
    require(n==24 and np.isfinite(a).all() and np.isfinite(b).all(),'Final independent n must be 24')
    mean=float(d.mean());se=float(d.std(ddof=1)/np.sqrt(n));radius=float(stats.t.ppf(.975,n-1)*se)
    if project in ('device','signal','twin') and np.max(np.abs(d))<1e-14:p=1.
    else:p=1. if se==0 and mean==0 else (0. if se==0 else float(2*stats.t.sf(abs(mean/se),n-1)))
    wins=int((d < -tie_tolerance).sum());losses=int((d > tie_tolerance).sum())
    row=dict(project=project,scope=scope,family=family,candidate=candidate,reference=reference,
             n=n,candidate_mean=float(a.mean()),reference_mean=float(b.mean()),difference=mean,
             relative_change_percent=100*mean/float(b.mean()),ci95_low=mean-radius,ci95_high=mean+radius,
             paired_t_p=p,exact_sign_p=float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,
             wins=wins,ties=n-wins-losses,losses=losses,
             paired_values=[dict(seed=int(s),candidate=float(x),reference=float(y),difference=float(x-y)) for s,x,y in zip(table.index,a,b)])
    aliases={'difference':['difference','mean_difference'],'ci95_low':['ci_low','ci95_low','pointwise_ci_low'],
             'ci95_high':['ci_high','ci95_high','pointwise_ci_high'],'paired_t_p':['t_p','paired_t_p','p_t'],
             'exact_sign_p':['sign_p','exact_sign_p','p_sign']}
    for name in ['n','candidate_mean','reference_mean','difference','ci95_low','ci95_high','paired_t_p','exact_sign_p','wins','ties','losses']:
        key=next((k for k in aliases.get(name,[name]) if k in saved),None)
        require(key is not None,'Project report omitted '+name)
        equal_number(row[name],saved[key],project+' '+scope+' '+reference+' '+name,'_p' in name)
    row['_saved_holm']=saved.get('holm_p',saved.get('p_t_holm'))
    if project=='physical':
        practical=a-.99*b
        upper=float(practical.mean()+stats.t.ppf(1-.05/2,n-1)*stats.sem(practical))
        equal_number(upper,saved['practical_simultaneous95_high'],'Physical family practical bound')
        row['practical_simultaneous95_high']=upper
    elif project=='twin':
        practical=a-.995*b
        upper=float(practical.mean()+stats.t.ppf(1-.05/(2*2),n-1)*stats.sem(practical))
        equal_number(upper,saved['practical_simultaneous_upper'],'Twin simultaneous practical bound')
        row['practical_simultaneous95_high']=upper
    return row


def check_project(io,project,root,registry,all_rows):
    art=root/'artifacts/v15'/project;out=art/'final';seeds=registry[PROJECTS[project]]['final']
    frozen=io.read(root/'config/frozen_files.json')
    require(len(frozen)==762,'Frozen baseline inventory changed')
    for name,meta in frozen.items():require(io.sha(root/name)==meta['sha256'],'Frozen baseline changed')
    report=io.read(out/('INDEPENDENT_VERIFICATION.json' if project=='physical' else 'independent_verification.json'))
    # The Device response level is literally "null", not a missing category.
    data=io.csv(out/('rows.csv' if project=='signal' else 'per_seed.csv'),
                **({'keep_default_na':False} if project=='device' else {}))
    source_count=0
    if project=='device':
        selected=io.read(art/'selected_parameters.json')['selected_policy']
        lock=io.read(art/'protocol_lock.json');source_count=io.mapping(root,lock['source_sha256'])
        require(io.sha(art/'selected_parameters.json')==lock['selected_parameters_sha256'],'Device choice changed')
        start=io.read(out/'RUN_START.json');end=io.read(out/'COMPLETION.json')
        require(start['source_sha256']==lock['source_sha256'] and end['complete'],'Device execution/source mismatch')
        require(start['seeds']==seeds and end['seeds']==seeds,'Device final seed receipt mismatch')
        grid(data,['seed','condition','response_type','policy'],seeds,5*3*11)
        cartesian(data,dict(seed=seeds,condition=['ar1','seasonal','regime_shift','post_sentinel_shift','after_current_audit_shift'],
                  response_type=['homogeneous','heterogeneous','null'],policy=['none','sensitivity_optional','anchor_static','anchor_monitor_horizon',
                  'boundary_reimplementation','future_information_oracle','mpv_point','mpv_lower','mpv_safe','fresh_recent','fresh_cumulative']))
        require(set(data.response_type)=={'heterogeneous','homogeneous','null'},'Device response grid changed')
        np.testing.assert_allclose(data.total_objective_mse_plus_price,data.mse_mean+.02*data.total_actual_cost/data.decision_cases,atol=1e-12,rtol=0)
        np.testing.assert_allclose(data.total_actual_cost,data.upfront_total_cost+data.actual_deployment_cost+data.monitor_extra_query_cost+data.monitor_label_cost,atol=1e-12,rtol=0)
        require((data.total_actual_cost<=.5*data.decision_cases+1e-9).all(),'Device budget exceeded')
        primary=data[data.response_type=='heterogeneous'];table=primary.groupby(['seed','policy']).total_objective_mse_plus_price.mean().unstack()
        for ref in ['anchor_monitor_horizon','sensitivity_optional','none']:
            saved=next(x for x in report['comparisons'] if x['family']=='primary' and x['reference']==ref)
            all_rows.append(paired(project,'heterogeneous_five_conditions',table,selected,ref,'device_primary',seeds,saved))
        cells=primary.groupby(['condition','policy']).total_objective_mse_plus_price.mean().unstack()
        stable=all(cells.loc[c,selected]<=1.01*cells.loc[c,ref] for c in ['ar1','seasonal'] for ref in ['anchor_monitor_horizon','sensitivity_optional'])
        shift=all(cells.loc[c,selected]<=1.005*cells.loc[c,'none'] for c in ['regime_shift','post_sentinel_shift','after_current_audit_shift'])
        gate_values={'stable_harm_within_1_percent':stable,'shift_harm_within_0_5_percent':shift}
    elif project=='market':
        selected='selected_policy';lock=io.read(root/'v15/market/pre_final_lock.json')
        source_count=io.mapping(root,lock['source_hashes'])
        require(io.sha(root/'v15/market/selected_parameters.json')==lock['selected_parameters_sha256'],'Market choice changed')
        start=io.read(out/'final_run_started.json');end=io.read(out/'completion.json')
        require(start['protocol_lock_sha256']==end['protocol_lock_sha256']==io.sha(root/'v15/market/pre_final_lock.json'),'Market final receipt mismatch')
        grid(data,['seed','domain','method'],seeds,2*14)
        market_methods=['legacy_full','legacy_early','v11_input','v11_endpoint','residual_endpoint','direct_endpoint',
                        'residual_global','residual_recent_guard','v14_selected','time_direct_h24','time_direct_h168','origin_direct','time_residual_h168','selected_policy']
        cartesian(data,dict(seed=seeds,domain=['DE_KN_residential3','DE_KN_residential4'],method=market_methods))
        require(set(data.domain)=={'DE_KN_residential3','DE_KN_residential4'},'Market external population changed')
        require(set(data.track)=={'external'},'Market final mixes development tracks')
        table=data.groupby(['seed','method']).primary_loss.mean().unstack()
        for ref in ['v11_input','residual_endpoint']:
            saved=next(x for x in report['contrasts'] if x['reference']==ref)
            all_rows.append(paired(project,'two_external_households',table,selected,ref,'market_primary',seeds,saved,0.))
        state=io.csv(out/'state_per_seed.csv');grid(state,['seed','domain','state','method'],seeds,2*3*14)
        cartesian(state,dict(seed=seeds,domain=['DE_KN_residential3','DE_KN_residential4'],state=[0,1,2],method=market_methods))
        cells=state.groupby(['domain','state','method']).conditional_loss.mean().unstack()
        sites=data.groupby(['domain','method']).primary_loss.mean().unstack()
        harms=[float((x[selected]/x[ref]-1).max()) for x in [cells,sites] for ref in ['v11_input','residual_endpoint']]
        gate_values={'mean_improvement_vs_v11':table[selected].mean()<=.995*table.v11_input.mean(),
                     'raw_endpoint_harm':table[selected].mean()<=1.001*table.residual_endpoint.mean(),
                     'domain_state_harm':max(harms)<=.01+1e-12}
    elif project=='signal':
        selected='component_safe';lock=io.read(root/'v15/signal/LOCK.json')
        source_count=io.mapping(root,lock['source_sha256']);io.mapping(root,lock['artifact_sha256'])
        start=io.read(art/'FINAL_STARTED.json');end=io.read(art/'FINAL_COMPLETED.json')
        require(start['lock_sha256']==end['lock_sha256']==io.sha(root/'v15/signal/LOCK.json'),'Signal final receipt mismatch')
        require(start['seeds']==seeds,'Signal final seeds changed')
        grid(data,['seed','operator','scenario','delay','method'],seeds,10*3*18)
        signal_protocol=io.read(root/'v15/signal/protocol.json')
        cartesian(data,dict(seed=seeds,operator=['weak_original','strong_control'],scenario=['stable','prior_shift','partial_law_shift',
                  'combined_prior_law_shift','same_events_law_shift'],delay=[0,24,96],method=signal_protocol['output_methods']))
        np.testing.assert_allclose(data.objective,data.episode_average_log_loss+.1*data.current_label_requests/1024,atol=1e-12,rtol=0)
        for delay in [0,24,96]:
            table=data[data.delay==delay].groupby(['seed','method']).objective.mean().unstack()
            for ref in ['v12','fixed_certified','fixed_supervised']:
                saved=next(x for x in report['comparisons'] if x['delay']==delay and x['reference']==ref)
                all_rows.append(paired(project,str(delay),table,selected,ref,'signal_delay'+str(delay),seeds,saved))
        pivot=data.pivot(index=['seed','operator','scenario','delay'],columns='method',values='objective')
        harms=(pivot[selected]-pivot.v12).groupby(['operator','scenario','delay']).mean()
        weak=data[(data.operator=='weak_original')&(data.scenario=='prior_shift')].groupby(['delay','method']).wrong_early_stop.mean().unstack()
        stable=data[data.scenario.isin(['stable','same_events_law_shift'])].groupby(['delay','method']).objective.mean().unstack()
        gate_values={'maximum_cell_harm_within_0_02':harms.max()<=.02,
                     'lower_weak_prior_wrong_stop_delay0_and96':all(weak.loc[d,selected]<weak.loc[d,'v12'] for d in [0,96]),
                     'stable_full_law_no_erased_J_benefit':(stable[selected]-stable.v12<=1e-12).all()}
        generation=io.read(out/'GENERATION.json');protocol=io.read(root/'v15/signal/protocol.json')
        require(generation['generator_offset']==protocol['offset']+protocol['phase_rng_offsets']['final'],'Signal final uses superseded RNG namespace')
        require(io.read(art/'selection/GENERATION.json')['generator_offset']!=generation['generator_offset'],'Signal phase RNG alias')
    elif project=='physical':
        selected=io.read(art/'selected_parameters.json')['selected_variant'];cfg=io.read(root/'v15/physical/protocol.json')
        lock=io.read(art/'protocol_lock.json');source_count=io.mapping(root,lock['files']);io.mapping(root,lock['prefinal_artifacts'])
        start=io.read(art/'final_run_started.json');end=io.read(out/'RUN.json')
        require(start['protocol_lock_sha256']==io.sha(art/'protocol_lock.json') and start['final_evaluation_attempt']==1,'Physical final receipt mismatch')
        require(start['seeds']==seeds,'Physical final seeds changed')
        grid(data,['seed','mechanism','cell','contract','noise_mode','method'],seeds)
        common=['family_audit','v12_gray7','v12_weighted','frozen_base','target36_unchecked','target72_unchecked','target108_unchecked','target144_unchecked',
                'v14_cellwise_observed','v14_stability','v14_hierarchical','v14_safe','safe_depth1','safe_depth2','point_depth2']
        common+=['path_w%03d'%round(w*100) for w in cfg['weights']]
        for contract,extra in [('iid',['legacy_joint']),('corr',['legacy_block3','target108_block3','target72_block3'])]:
            cartesian(data[data.contract==contract],dict(seed=seeds,mechanism=list(cfg['mechanisms']),cell=cfg['cells'],noise_mode=cfg['noise_modes'],method=common+extra))
        require(data.groupby(['seed','contract','noise_mode','method']).size().eq(12).all(),'Physical missing mechanism/cell')
        for contract,modes in cfg['primary_contracts'].items():
            table=data[(data.contract==contract)&data.noise_mode.isin(modes)].groupby(['seed','method']).response_mae_kwh.mean().unstack()
            saved=next(x for x in report['primary'] if x['contract']==contract)
            all_rows.append(paired(project,contract,table,selected,'v12_gray7','physical_primary',seeds,saved))
        require(data.n_observed_pairs.max()==144,'Physical budget changed')
        require(data[data.method.isin([selected,'v12_gray7'])].n_observed_pairs.eq(144).all(),'Physical primary pair budgets differ')
        require((data.anchor_max_change_kwh==0).all() and data.constraint_min_slack.min()>=-1e-8,'Physical constraints failed')
        cal=io.csv(art/'calibration/independent_harm_comparisons.csv')
        require(len(cal)==30,'Physical calibration family changed')
        require(bool((cal.exact_family95_excess_upper<=.005).all())==report['calibration']['passed'],'Physical calibration gate contradicts evidence')
        gate_values={}
    else:
        selected=io.read(art/'selected_parameters.json')['selected_method']
        lock=io.read(art/'protocol_lock.json');source_count=io.mapping(root,lock['source_sha256'])
        io.mapping(art,lock['prepared_development_sha256'])
        require(io.sha(art/'selected_parameters.json')==lock['selected_parameters_sha256'],'Twin choice changed')
        start=io.read(out/'RUN_START.json');end=io.read(out/'COMPLETION.json')
        require(start['source_sha256']==lock['source_sha256'] and end['complete'],'Twin final execution/source mismatch')
        require(end['source_sha256']==lock['source_sha256'] and report['verified'],'Twin final source or verifier failure')
        require(end['per_seed_sha256']==io.sha(out/'per_seed.csv') and end['phase_per_seed_sha256']==io.sha(out/'phase_per_seed.csv'),'Twin final aggregate digest mismatch')
        require(start['seeds']==end['seeds']==seeds,'Twin final seeds changed')
        grid(data,['seed','track','condition','scenario','method'],seeds,5*2*18)
        twin_methods=['latent_direct','v12_common','v12_conditional','settled_global','settled_conditional','lower_only','upper_only',
                      'ew_eta0p03','ew_eta0p1','fixed_share_eta0p03','fixed_share_eta0p1','optimistic_eta0p03','optimistic_eta0p1',
                      'fixed_share_eta0p03_unclipped','fixed_share_eta0p1_unclipped','tail_separate','tail_outward','tail_lower_only']
        track_conditions={'controlled':['rho_0','rho_0.8','rho_0.95'],'external':['DE_KN_residential3','DE_KN_residential4']}
        for track,conditions in track_conditions.items():
            cartesian(data[data.track==track],dict(seed=seeds,condition=conditions,scenario=['independent','release_bias_shift'],method=twin_methods))
        require(set(data[data.track=='external'].condition)=={'DE_KN_residential3','DE_KN_residential4'},'Twin external population changed')
        np.testing.assert_allclose(data.mean_interval_score,data.mean_width+data.lower_tail_penalty+data.upper_tail_penalty,atol=1e-11,rtol=1e-11)
        for track in ['controlled','external']:
            table=data[data.track==track].groupby(['seed','method']).mean_interval_score.mean().unstack()
            saved=next(x for x in report['comparisons'] if x['family']=='primary' and x['track']==track)
            all_rows.append(paired(project,track,table,selected,'latent_direct','twin_primary',seeds,saved))
        phases=io.csv(out/'phase_per_seed.csv');gate_values={}
        harm_rows=report['harm_checks']
        required_keys={(track,phase,metric) for track in ['controlled','external'] for phase,metric in
                       [('all','lower_tail_penalty'),('all','upper_tail_penalty'),('first120','mean_interval_score'),('later','mean_interval_score')]}
        require(len(harm_rows)==8 and {(r['track'],r['phase'],r['metric']) for r in harm_rows}==required_keys,'Twin harm family omitted or added a required check')
        phase_pass=[];tail_pass=[];observed=[]
        for row in harm_rows:
            source=data if row['phase']=='all' else phases[phases.phase==row['phase']]
            sub=source[(source.track==row['track'])&source.method.isin([selected,'latent_direct'])]
            cartesian(sub,dict(seed=seeds,condition=track_conditions[row['track']],scenario=['independent','release_bias_shift'],method=[selected,'latent_direct']))
            complete=bool((sub.n_observed>0).all() and np.isfinite(sub[row['metric']]).all());observed.append(complete)
            if complete:
                means=sub.groupby('method')[row['metric']].mean()
                passed=means[selected]<=1.01*means.latent_direct+(0 if row['metric']=='mean_interval_score' else 1e-12)
                equal_number(means[selected],row['candidate'],'Twin harm candidate')
                equal_number(means.latent_direct,row['reference'],'Twin harm reference')
            else:passed=False
            require(bool(passed)==row['passed'],'Twin harm gate discrepancy')
            (tail_pass if row['phase']=='all' else phase_pass).append(bool(passed))
        gate_values={'every_required_phase_and_tail_cell_observed':all(observed),
                     'lower_upper_tail_harm_within_1_percent':all(tail_pass),'first120_later_harm_within_1_percent':all(phase_pass)}
    if project!='physical':
        for name,value in gate_values.items():require(bool(value)==report['gates'][name],'Gate discrepancy: '+project+'/'+name)
    return dict(selected=selected,source_files_verified=source_count,final_rows=len(data),
                report=report,independently_recomputed_nonprimary_gates={k:bool(v) for k,v in gate_values.items()})


def main():
    p=argparse.ArgumentParser();p.add_argument('--worktree-parent',type=Path);p.add_argument('--prior-root',type=Path)
    p.add_argument('--allow-incomplete',action='store_true');args=p.parse_args()
    io=Inputs();registry=io.read(ROOT/'config/v15_seed_registry.json')
    seeds=[x for project in registry.values() for group in project.values() if isinstance(group,list) for x in group]
    old=io.read(ROOT/'config/v14_seed_registry.json');oldseeds=[x for project in old.values() for group in project.values() if isinstance(group,list) for x in group]
    require(len(seeds)==280 and len(set(seeds))==280 and not set(seeds)&set(oldseeds),'Seed registry overlap or count mismatch')
    for value in registry.values():require([len(value[k]) for k in ['development','selection','final']]==[12,12,24],'Seed phase count changed')
    rows=[];details={};missing=[]
    for project in PROJECTS:
        root=(args.worktree_parent/('worktree-v15-'+project)) if args.worktree_parent else ROOT
        path=root/'artifacts/v15'/project/'final'/('INDEPENDENT_VERIFICATION.json' if project=='physical' else 'independent_verification.json')
        if not path.exists():
            missing.append(project);continue
        details[project]=check_project(io,project,root,registry,rows)
    require(not missing or args.allow_incomplete,'Missing completed projects: '+str(missing))
    families=sorted({r['family'] for r in rows})
    for family in families:
        members=sorted([r for r in rows if r['family']==family],key=lambda r:r['paired_t_p']);last=0.
        for index,row in enumerate(members):
            last=max(last,min(1.,row['paired_t_p']*(len(members)-index)))
            row['holm_p']=last;equal_number(last,row.pop('_saved_holm'),'Holm '+family,True)
    if not missing:require(len(rows)==18 and len(families)==7,'Primary family specification changed')
    for project,detail in details.items():
        rr=[r for r in rows if r['project']==project];report=detail['report']
        if project=='device':
            main=next(r for r in rr if r['reference']=='anchor_monitor_horizon')
            derived={'mean_improvement_at_least_0_5_percent':main['relative_change_percent']<=-.5,'primary_holm_below_0_05':main['holm_p']<.05}
        elif project=='market':derived={'primary_holm':all(r['holm_p']<.05 for r in rr)}
        elif project=='signal':
            pp=[r for r in rr if r['reference']=='v12' and r['scope'] in ['0','96']]
            derived={'improvement_at_least_0_01_delay0_and96':all(r['difference']<=-.01 for r in pp),'holm_below_0_05_delay0_and96':all(r['holm_p']<.05 for r in pp)}
        elif project=='twin':derived={'both_tracks_mean_improvement_at_least_0_5_percent':all(r['relative_change_percent']<=-.5 for r in rr),
                                    'both_tracks_primary_holm_below_0_05':all(r['holm_p']<.05 for r in rr),
                                    'both_tracks_simultaneous_practical_bound_below_zero':all(r['practical_simultaneous95_high']<0 for r in rr)}
        else:
            derived={r['scope']:r['relative_change_percent']<=-1 and r['practical_simultaneous95_high']<0 and r['holm_p']<.05 for r in rr}
            for scope,value in derived.items():require(bool(value and report['calibration']['passed'])==report['promotion'][scope],'Physical promotion contradiction')
        if project!='physical':
            for name,value in derived.items():require(bool(value)==report['gates'][name],'Primary gate discrepancy: '+name)
            promotion=report.get('promote',report.get('promotion'))
            require(bool(promotion)==all(report['gates'].values()),'Promotion contradicts locked gates')
        detail['independently_recomputed_primary_gates']={k:bool(v) for k,v in derived.items()}
        detail['decision']=report['decision'];detail['project_report_sha256']=io.sha((args.worktree_parent/('worktree-v15-'+project) if args.worktree_parent else ROOT)/'artifacts/v15'/project/'final'/('INDEPENDENT_VERIFICATION.json' if project=='physical' else 'independent_verification.json'))
        del detail['report']
    prior=io.read(ROOT/'config/v15_prior_evidence_snapshot.json')['files'];prior_checked=0;prior_missing=[]
    prior_root=args.prior_root or ROOT
    for name,meta in prior.items():
        path=prior_root/name
        if not path.is_file():prior_missing.append(name);continue
        require(io.sha(path)==meta['sha256'],'Historical evidence modified: '+name);prior_checked+=1
    require(not prior_missing or args.allow_incomplete,'Prior evidence missing; provide --prior-root with complete v14 artifacts')
    io.unchanged()
    result=dict(status='PASS' if not missing and not prior_missing else 'INCOMPLETE',passed=not missing and not prior_missing,
                verified_utc=datetime.now(timezone.utc).isoformat(),projects=details,missing_projects=missing,
                primary_contrasts=len(rows),holm_families=len(families),independent_final_seeds_per_project=24,
                registry_seeds=280,main_evaluation_seeds=240,prior_files_checked=prior_checked,
                prior_files_missing=len(prior_missing),input_files_hashed=len(io.hashes),
                imports_experiment_or_project_verifier=False,experiments_rerun=False,inputs_unchanged=True,
                statistical_scope='Pointwise 95% CIs; seven prespecified Holm families, not a single 18-test global family; fixed external population of two shared households',
                comparisons=rows,input_sha256={str(k):v for k,v in io.hashes.items()})
    out=ROOT/'artifacts/v15/integration';out.mkdir(parents=True,exist_ok=True)
    (out/'INTEGRATED_VERIFICATION.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    pd.DataFrame([{k:v for k,v in r.items() if k!='paired_values'} for r in rows]).to_csv(out/'primary_comparisons.csv',index=False,float_format='%.17g')
    print(json.dumps({k:v for k,v in result.items() if k not in ['comparisons','input_sha256','projects']},indent=2))


if __name__=='__main__':main()
