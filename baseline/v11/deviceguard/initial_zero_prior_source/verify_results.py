from __future__ import annotations
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
from methods import HERE

def verify(folder):
    folder=Path(folder);c=json.loads((HERE/'protocol.json').read_text());r=pd.read_csv(folder/'per_seed.csv');p=pd.read_csv(folder/'primary_comparisons.csv')
    total=r.upfront_total_cost+r.actual_deployment_cost+r.monitor_extra_query_cost+r.monitor_label_cost
    checks=dict(cost_ledger=bool(np.max(np.abs(total-r.total_actual_cost))<1e-9),
        objective=bool(np.max(np.abs(r.mse_mean+r.price*total/r.decision_cases-r.total_objective_mse_plus_price))<1e-12),
        cap=bool(np.all(total<=np.floor(r.budget_per_case*r.decision_cases)+1e-9)),late_queries_zero=bool((r.late_purchases==0).all()),
        baseline_none_cost_zero=bool((r[r.policy=='none'].total_actual_cost==0).all()),unchanged_updater=bool((r.updater=='unchanged_fitted').all()),
        initial_frozen=bool(r.initial_model_frozen_before_test.all()),no_full_dp_claim=bool((r.target_audit_is_dp==False).all()))
    q=pd.read_csv(folder/'monitor_queries.csv');u=pd.read_csv(folder/'monitor_updates.csv')
    used=q[q.used_at_clock.notna()]
    checks['matured_only']=bool((used.label_arrival_clock<used.used_at_clock).all())
    checks['update_maturity']=bool((u.latest_label<u.clock).all())
    checks['queries_meet_deadline']=bool((q.measurement_clock<q.arrival_time).all() and (q.arrival_time<=q.deadline).all() and (q.deadline<q.target_time).all())
    checks['monitor_labels_not_unrequested']=bool(used.position.notna().all())
    aq=pd.read_csv(folder/'audit_queries.csv')
    checks['audit_gain_identity']=bool(np.max(np.abs(aq.fitted_actual_gain-(2*aq.residual*aq.fitted_delta-aq.fitted_delta**2)))<1e-12)
    for (_,_,_,price,kind),g in aq.groupby(['seed','condition','response_type','price','audit_kind']):
        if kind=='adaptive':
            prev=-np.inf
            for stage,gg in g.groupby('audit_stage'):
                assert gg.measurement_clock.min()>prev;prev=gg.label_arrival_clock.max()
    checks['adaptive_prospective_batches']=True
    checks['exact_rows']=len(r)==r.seed.nunique()*5*3*4*8
    checks['statistical_unit']=bool((p.n_units==r.seed.nunique()).all())
    assert all(checks.values()),checks
    report=dict(checks=checks,all_passed=True,raw_rows=len(r),seeds=sorted(r.seed.unique().tolist()),primary_comparisons=len(p),
        replay_scope='separate first-seed full generator rerun; numerical CSV comparison performed after final',
        unbounded_mse=True,confidence_certificate=False,actual_operational_service=False)
    (folder/'VERIFICATION.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':import sys;print(json.dumps(verify(sys.argv[1]),indent=2))
