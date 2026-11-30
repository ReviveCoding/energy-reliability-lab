"""Independent statistics and receipt checks; never imports experiment runtime."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT/'artifacts/v14/device'
METRIC = 'total_objective_mse_plus_price'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def comparison(table, candidate, reference, family, name, condition=None):
    cell = table if condition is None else table[table.condition == condition]
    paired = cell.groupby(['seed','policy'])[METRIC].mean().unstack('policy')[[candidate,reference]].dropna()
    difference = paired[candidate].to_numpy()-paired[reference].to_numpy()
    n = len(difference)
    mean = float(difference.mean())
    se = float(stats.sem(difference)) if n > 1 else 0.
    radius = float(stats.t.ppf(.975,n-1)*se) if n > 1 else 0.
    if np.max(np.abs(difference)) < 1e-14:
        p = 1.
    elif se == 0:
        p = 0.
    else:
        p = float(stats.ttest_rel(paired[candidate],paired[reference]).pvalue)
    wins, losses = int((difference < -1e-12).sum()),int((difference > 1e-12).sum())
    sign_p = float(stats.binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.
    reference_mean = float(paired[reference].mean())
    return dict(name=name,family=family,candidate=candidate,reference=reference,
                scope=condition or 'five_condition_macro',n=n,
                candidate_mean=float(paired[candidate].mean()),reference_mean=reference_mean,
                difference=mean,ci_low=mean-radius,ci_high=mean+radius,
                relative_change=mean/reference_mean,t_p=p,sign_p=sign_p,
                wins=wins,ties=n-wins-losses,losses=losses,
                paired_values=[dict(seed=int(index),candidate=float(row[candidate]),reference=float(row[reference]))
                               for index,row in paired.iterrows()])


def holm(rows):
    for family in {row['family'] for row in rows}:
        members=sorted([row for row in rows if row['family']==family],key=lambda row:row['t_p'])
        previous=0.
        for rank,row in enumerate(members):
            previous=max(previous,min(1.,row['t_p']*(len(members)-rank)))
            row['holm_p']=previous


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['development','selection','final'])
    args=ap.parse_args()
    out=ARTIFACTS/args.phase
    completion=json.loads((out/'COMPLETION.json').read_text())
    assert completion['complete'] and completion['per_seed_sha256']==sha(out/'per_seed.csv')
    data=pd.read_csv(out/'per_seed.csv',keep_default_na=False)
    selected=json.loads((ARTIFACTS/'selected_parameters.json').read_text())['selected_process_rate']
    data=data[(~data.policy.str.startswith('mpv_')) | (data.process_rate==selected)]
    expected_seeds=json.loads((ROOT/'config/v14_seed_registry.json').read_text())['deviceguard_sense'][args.phase]
    assert sorted(data.seed.unique())==sorted(expected_seeds)
    assert len(data)==len(expected_seeds)*5*3*9
    assert not data.duplicated(['seed','condition','response_type','policy']).any()
    assert set(data.response_type)=={'homogeneous','heterogeneous','null'}
    assert np.allclose(data[METRIC],data.mse_mean+.02*data.total_actual_cost/data.decision_cases,atol=1e-12,rtol=0)
    assert np.allclose(data.total_actual_cost,data.upfront_total_cost+data.actual_deployment_cost+data.monitor_extra_query_cost+data.monitor_label_cost,atol=1e-12,rtol=0)
    assert (data.total_actual_cost<=np.floor(.5*data.decision_cases)+1e-9).all()
    assert (data.anchor_forbidden_purchases==0).all()
    assert (data.late_purchases==0).all()
    rows=[]
    primary=data[data.response_type=='heterogeneous']
    for ref in ('anchor_monitor_horizon','sensitivity_optional','none'):
        rows.append(comparison(primary,'mpv_safe',ref,'primary',f'safe_vs_{ref}_macro'))
    for condition in ('ar1','seasonal'):
        for ref in ('anchor_monitor_horizon','sensitivity_optional'):
            rows.append(comparison(primary,'mpv_safe',ref,'state_harm',f'{condition}_vs_{ref}',condition))
    for condition in ('regime_shift','post_sentinel_shift','after_current_audit_shift'):
        rows.append(comparison(primary,'mpv_safe','none','state_harm',f'{condition}_vs_none',condition))
    for cand,ref,name in [('mpv_point','anchor_monitor_horizon','point_vs_v12'),('mpv_lower','mpv_point','lower_vs_point'),
                          ('mpv_safe','mpv_lower','safe_vs_lower'),('boundary_reimplementation','anchor_monitor_horizon','boundary_reimplementation_vs_v12')]:
        rows.append(comparison(primary,cand,ref,'mechanism',name))
    holm(rows)
    by_name={row['name']:row for row in rows}
    main_row=by_name['safe_vs_anchor_monitor_horizon_macro']
    stable=all(row['relative_change']<=.01 for row in rows if row['family']=='state_harm' and row['scope'] in ('ar1','seasonal'))
    shift=all(row['relative_change']<=.005 for row in rows if row['family']=='state_harm' and row['reference']=='none')
    test=subprocess.run([sys.executable,'-B',str(ROOT/'v14/device/test_contracts.py')],cwd=ROOT,capture_output=True,text=True)
    (out/'verification_tests.txt').write_text(test.stdout+test.stderr)
    assert test.returncode==0
    baseline=subprocess.run([sys.executable,'-B',str(ROOT/'start.py'),'--check'],cwd=ROOT,capture_output=True,text=True,check=True)
    receipt_rows=0
    for seed in expected_seeds:
        ck=out/'checkpoints'/str(seed)
        marker=json.loads((ck/'COMPLETION.json').read_text())
        assert all(sha(ck/name)==digest for name,digest in marker['sha256'].items())
        monitor=pd.read_csv(ck/'monitor_queries.csv.gz',keep_default_na=False)
        if len(monitor):
            receipt_rows+=len(monitor)
            assert (monitor.measurement_clock<monitor.arrival_time).all()
            assert (monitor.arrival_time<=monitor.deadline).all()
            assert (monitor.deadline<monitor.target_time).all()
            assert (monitor.target_time<monitor.label_arrival_clock).all()
            used=pd.to_numeric(monitor.used_at_clock,errors='coerce')
            assert (monitor.loc[used.notna(),'label_arrival_clock']<used[used.notna()]).all()
            for _,group in monitor.groupby(['condition','response_type','policy','process_rate']):
                assert not group.position.duplicated().any()
                expected_labels=len(group[['household_index','window','case']].drop_duplicates())
                assert abs(group.label_cost.sum()-2.*expected_labels)<1e-12
    gates=dict(mean_improvement_at_least_0_5_percent=main_row['relative_change']<=-.005,
               primary_holm_below_0_05=main_row['holm_p']<.05,
               stable_harm_within_1_percent=stable,shift_harm_within_0_5_percent=shift,
               cost_timing_leakage_tests=True,baseline_preserved=True)
    report=dict(phase=args.phase,independent_runtime_imports=False,selected_process_rate=selected,
                independent_unit='seed after averaging five conditions',seed_count=len(expected_seeds),
                comparison_families={'primary':3,'state_harm':7,'mechanism':4},comparisons=rows,
                gates=gates,promote=bool(args.phase=='final' and all(gates.values())),
                decision='retain_v12' if args.phase=='final' else 'development_or_selection_only',
                receipt_rows_checked=receipt_rows,baseline_check=baseline.stdout.strip(),
                original_v13_replay='NOT_VERIFIED_MISSING_SOURCE',
                scope='simulated data; no operational energy savings, complete privacy, or safety guarantee',
                launch_opportunity_cost='Excluded by inherited deferrable-batch J; waiting clocks reported')
    if report['promote']:
        report['decision']='eligible_under_declared_simulator_contract'
    (out/'independent_verification.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    pd.DataFrame([{k:v for k,v in row.items() if k!='paired_values'} for row in rows]).to_csv(out/'comparisons.csv',index=False,float_format='%.17g')
    print(json.dumps({k:report[k] for k in ('phase','seed_count','gates','promote','decision')},indent=2))


if __name__=='__main__':
    main()
