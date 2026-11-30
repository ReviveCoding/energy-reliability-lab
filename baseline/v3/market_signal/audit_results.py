from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from common import ROOT,LAB,check_lock,digest,dump
from run_addendum import check_addendum

def read(path):
    return pd.read_csv(path,keep_default_na=False,na_values=[''])

def audit(results,addendum):
    check_lock();check_addendum()
    m=read(results/'market_rows.csv');s=read(results/'signal_offline_rows.csv');o=read(results/'signal_online_rows.csv');a=read(addendum/'residual_aux_rows.csv')
    assert [len(m),len(s),len(o),len(a)]==[288,1056,128,144]
    assert set(s.dgp)=={'independent','dependent','null'}
    for frame,keys,metrics in [(m,['dataset','seed','method'],['weighted_mse','worst_path_mse']),
        (s,['dgp','scenario','seed','method'],['log_score','brier','ordered_crps']),
        (o,['scenario','seed','method'],['log_score','post_log_score']),
        (a,['condition','seed','method'],['mse','unshrunk_mse'])]:
        assert not frame.duplicated(keys).any()
        assert np.isfinite(frame[metrics].to_numpy(float)).all()
        assert set(frame.seed)==set(range(8))
    family=m[m.method.str.startswith(('aux_','noaux_','null_aux_'))]
    assert (family.candidate_count==3).all() and (family.candidate_updates==480).all()
    for prefix in ('aux','noaux','null_aux'):
        assert len(family[family.method.str.startswith(prefix+'_')])==64
    hard=s[s.method.str.startswith('hard_')]
    assert hard.issued_prior_max_abs.max()<2e-10
    budget=s[s.method.str.startswith('budget')]
    assert (budget.column_max_l1<=budget.epsilon_prior+2e-10).all()
    assert (budget.row_max_l1<=budget.epsilon_release+2e-10).all()
    assert (budget.supplied_law_max_l1<=budget.epsilon_prior+budget.epsilon_release+3e-10).all()
    assert (budget.root_leaf_max_l1<=2*(budget.epsilon_prior+budget.epsilon_release)+5e-10).all()
    assert (s.fit_labels==2400).all() and (s.tune_labels==400).all() and (s.selection_labels==800).all()
    for method in ('two_clock','mature_only'):
        assert (o[o.method==method].target_updates==640).all()
        assert (o[o.method==method].event_updates==1280).all()
    assert (o[o.method=='event_only'].target_updates==0).all()
    assert (o[o.method=='frozen'].event_updates==0).all()
    assert o.maximum_coherence_error.max()<2e-10
    trace=read(results/'signal_online_trace.csv')
    mature=trace[trace.method.isin(['two_clock','mature_only'])]
    assert (mature.target_updates==np.maximum(0,mature.time-24+1)).all()
    assert (trace[trace.method.isin(['frozen','event_only'])].target_updates==0).all()
    assert (a.candidate_count==1).all() and (a.gradient_updates==1200).all()
    res=a[a.method=='residual_aux'].set_index(['condition','seed'])
    skip=a[a.method=='raw_aux_with_frozen_skip'].set_index(['condition','seed'])
    np.testing.assert_array_equal(res[['mse','unshrunk_mse','gamma']],skip[['mse','unshrunk_mse','gamma']])
    prior=json.loads((results/'RUN_START.json').read_text())['source_sha256']
    for name in ('market_signal/run.py','v2/market_signal/signal_methods.py'):
        assert digest(LAB/name)==prior[name]
    selected=s[s.method=='budget_selected'].merge(s[s.method=='hard_selected_bridge'],on=['dgp','scenario','seed'],suffixes=('_budget','_hard'))
    event_failure=(selected.event1_log_score_budget-selected.event1_log_score_hard>.01)|(selected.event2_log_score_budget-selected.event2_log_score_hard>.01)
    return dict(status='passed',rows=dict(market=len(m),signal_offline=len(s),signal_online=len(o),residual_addendum=len(a)),
        primary_metric_finite=True,literal_null_preserved=True,equal_three_candidate_budget=True,
        hard_max_coordinate_error=float(hard.issued_prior_max_abs.max()),
        budget_max_column_l1=float(budget.column_max_l1.max()),budget_max_row_l1=float(budget.row_max_l1.max()),
        budget_selected_test_event_noninferiority_failures=int(event_failure.sum()),budget_selected_cases=len(selected),
        online_max_coherence_error=float(o.maximum_coherence_error.max()),online_trace_rows=len(trace),
        online_target_access_time_checked=True,skip_residual_identical=True,old_dependencies_unchanged=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--results',type=Path,default=ROOT/'results');parser.add_argument('--addendum',type=Path,default=ROOT/'addendum_results')
    args=parser.parse_args();result=audit(args.results,args.addendum);dump(ROOT/'audit_results.json',result);print(json.dumps(result,indent=2))
