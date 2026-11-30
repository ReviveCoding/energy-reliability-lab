from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json
from pathlib import Path
import numpy as np
from scipy import stats
from methods import HERE
from analysis import read_csv,dump,completeness,primary_frame,holm,KEYS

def verify(folder):
    folder=Path(folder);c=json.loads((HERE/'protocol.json').read_text())
    r=read_csv(folder/'per_seed.csv');p=read_csv(folder/'primary_comparisons.csv');ag=read_csv(folder/'aggregate.csv')
    checks={};total=r.upfront_total_cost+r.actual_deployment_cost+r.monitor_extra_query_cost+r.monitor_label_cost
    start=json.loads((folder/'RUN_START.json').read_text())
    checks['full_grid_including_literal_null']=completeness(r,c,start['seeds'])['passed']
    if start['mode'] in ('development','selection','final'):
        checks['complete_prespecified_seed_list']=start['seeds']==c['final_seeds' if start['mode']=='final' else start['mode']+'_seeds']
    checks['aggregate_grid']=len(ag)==5*3*2*2*len(c['v12']['policies']) and set(ag.response_type)==set(c['study']['response_types'])
    checks['cost_ledger']=bool(np.max(np.abs(total-r.total_actual_cost))<1e-9)
    checks['objective']=bool(np.max(np.abs(r.mse_mean+r.price*total/r.decision_cases-r.total_objective_mse_plus_price))<1e-12)
    checks['budget_cap']=bool((total<=np.floor(r.budget_per_case*r.decision_cases)+1e-9).all())
    checks['query_deadline']=bool((r.late_purchases==0).all())
    checks['none_zero_cost']=bool((r[r.policy=='none'].total_actual_cost==0).all())
    checks['anchor_never_reopens']=bool((r[r.policy.str.startswith('anchor_')].anchor_forbidden_purchases==0).all())
    checks['unchanged_updater']=bool((r.updater=='unchanged_fitted').all())
    checks['no_full_dp_claim']=bool((r.target_audit_is_dp==False).all())
    aq=read_csv(folder/'audit_queries.csv');rc=read_csv(folder/'receipts.csv');ak=['seed','condition','response_type','audit_kind','price'];recs=rc.set_index(ak)
    errors=[];audit_groups=0
    for key,g in aq.groupby(ak,dropna=False):
        rr=recs.loc[key];audit_groups+=1;labels=len(g[['household_id','window','case']].drop_duplicates())
        errors.append(abs(g.query_cost.sum()+labels*c['study']['target_label_cost']-rr.total_upfront_cost))
        assert len(g)==rr.queries and labels==rr.unique_labels and rr.deployment_launch_clock>g.label_arrival_clock.max()
        if key[3]=='adaptive':
            prev=-np.inf;households=set()
            for stage,part in g.groupby('audit_stage'):
                assert part.measurement_clock.min()>prev and not households&set(part.household_id)
                households|=set(part.household_id);prev=part.label_arrival_clock.max()
    checks['all_audit_receipts_including_null']=max(errors)==0 and audit_groups==len(rc)
    checks['audit_gain_identity']=bool(np.max(np.abs(aq.fitted_actual_gain-(2*aq.residual*aq.fitted_delta-aq.fitted_delta**2)))<1e-12)
    for row in r.itertuples():
        if row.policy in ('none','sensitivity_optional') or not row.screen_pass:
            assert row.upfront_total_cost==0
        else:
            kind='adaptive' if row.policy=='conditional_adaptive_monitor' else 'fixed'
            key=(row.seed,row.condition,row.response_type,kind,row.price if kind=='adaptive' else -1.)
            assert row.upfront_total_cost==recs.loc[key].total_upfront_cost
            assert row.deployment_launch_clock==recs.loc[key].deployment_launch_clock
    checks['initial_audit_single_charge']=True
    mq=read_csv(folder/'monitor_queries.csv');updates=read_csv(folder/'monitor_updates.csv');trace=read_csv(folder/'stream_trace.csv')
    indexed=r.set_index(KEYS);monitor_errors=[]
    assert not mq.duplicated(KEYS+['position']).any()
    assert (mq.measurement_clock<mq.arrival_time).all() and (mq.arrival_time<=mq.deadline).all() and (mq.deadline<mq.target_time).all()
    for key,g in mq.groupby(KEYS,dropna=False):
        rr=indexed.loc[key];labels=len(g[['household_id','window','case']].drop_duplicates())
        monitor_errors.extend([abs(g.query_extra_cost.sum()-rr.monitor_extra_query_cost),abs(labels*c['study']['target_label_cost']-rr.monitor_label_cost),abs(g.label_cost.sum()-rr.monitor_label_cost)])
        assert len(g)==rr.monitor_requested and labels==rr.monitor_labels
        assert len(g)-g.query_extra_cost.sum()==rr.monitor_query_overlap
        used=g[g.used_at_clock.notna()];assert len(used)==rr.monitor_rows_used and len(g)-len(used)==rr.monitor_pending
        assert (used.label_arrival_clock<used.used_at_clock).all() and g[g.used_at_clock.isna()].residual.isna().all()
    checks['all_price_budget_monitor_receipts']=max(monitor_errors,default=0)==0
    checks['matured_only_updates']=bool((updates.latest_label<updates.clock).all())
    horizon=mq[mq.policy=='anchor_monitor_horizon']
    checks['horizon_no_unusable_late_labels']=bool((horizon.label_arrival_clock<horizon.last_eligible_decision_clock).all() and (r[r.policy=='anchor_monitor_horizon'].monitor_pending==0).all())
    for key,g in trace.groupby(KEYS,dropna=False):
        rr=indexed.loc[key];last=g.iloc[-1]
        assert last.cumulative_deployment_cost==rr.actual_deployment_cost
        assert last.cumulative_monitor_extra==rr.monitor_extra_query_cost+rr.monitor_label_cost
    checks['stream_ledger_matches']=True
    primary=primary_frame(r,c);numeric=[];computed=[]
    for row in p.to_dict('records'):
        sub=primary.groupby(['seed','policy']).total_objective_mse_plus_price.mean().unstack() if row['scope']=='5conditions' else primary[primary.condition==row['scope']].pivot(index='seed',columns='policy',values='total_objective_mse_plus_price')
        a=sub[row['candidate']].to_numpy();b=sub[row['reference']].to_numpy();d=a-b;n=len(d)
        assert n==row['n_pairs'] and n==r.seed.nunique()
        numeric.extend([abs(a.mean()-row['candidate_mean']),abs(b.mean()-row['reference_mean']),abs(d.mean()-row['diff'])])
        if n>1:
            se=d.std(ddof=1)/np.sqrt(n);width=float(stats.t.ppf(.975,n-1)*se)
            numeric.extend([abs(d.mean()-width-row['ci_low']),abs(d.mean()+width-row['ci_high'])])
        prob=float(stats.ttest_1samp(d,0).pvalue) if n>1 and d.std(ddof=1)>1e-15 else (1. if np.max(np.abs(d))<1e-12 or n==1 else 0.)
        numeric.append(abs(prob-row['p_t']));computed.append(prob)
        assert int((d<-1e-12).sum())==row['wins'] and int((d>1e-12).sum())==row['losses']
    for family,idx in p.groupby('family').groups.items():numeric.extend(abs(holm(np.asarray(computed)[idx])-p.loc[idx,'p_holm']))
    checks['paired_tests_CI_Holm_and_seed_directions']=max(numeric)<1e-10
    assert all(checks.values()),checks
    result=dict(all_passed=True,checks=checks,raw_rows=len(r),aggregate_cells=len(ag),audit_groups=audit_groups,
        audit_rows=len(aq),monitor_rows=len(mq),all_responses=sorted(r.response_type.unique()),
        max_cost_error=max(errors+monitor_errors),max_primary_numeric_error=max(numeric),
        no_risk_certificate=True,not_new_real_data=True)
    dump(folder/'VERIFICATION.json',result);print(json.dumps(result,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)));return result
if __name__=='__main__':verify(sys.argv[1])
