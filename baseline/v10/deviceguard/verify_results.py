import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib,subprocess
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import ttest_rel
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=HERE/'results';b=HERE/'reproduction';checks={}
    names=sorted(p.name for p in a.glob('*.csv'));assert names==sorted(p.name for p in b.glob('*.csv'))
    checks['csv_byte_reproduction']={n:sha(a/n)==sha(b/n) for n in names};assert all(checks['csv_byte_reproduction'].values())
    f=pd.read_csv(a/'per_seed.csv',keep_default_na=False);assert len(f)==16*5*3*4*6
    keys=['seed','condition','response_type','budget_per_case','price','policy'];assert not f.duplicated(keys).any()
    np.testing.assert_allclose(f.total_actual_cost,f.upfront_total_cost+f.actual_deployment_cost,rtol=0,atol=1e-10)
    assert np.all(f.total_actual_cost<=np.floor(f.budget_per_case*f.decision_cases)+1e-9)
    np.testing.assert_allclose(f.total_objective_mse_plus_price,f.mse_mean+f.price*f.total_actual_cost/f.decision_cases,rtol=0,atol=1e-12)
    assert f.late_purchases.eq(0).all() and f.target_audit_is_dp.eq(False).all()
    c=json.loads((HERE/'protocol.json').read_text());audit_h=c['v10']['audit_households']
    r=pd.read_csv(a/'receipts.csv');q=pd.read_csv(a/'audit_queries.csv')
    for vals,x in q.groupby(['seed','condition','response_type']):
        rr=r[(r.seed==vals[0])&(r.condition==vals[1])&(r.response_type==vals[2])].iloc[0]
        n=x[['household_index','window','case']].drop_duplicates().shape[0]
        assert n==rr.unique_labels;assert len(x)==audit_h*8
        assert abs(x.query_cost.sum()+2*n-rr.total_upfront_cost)<1e-9
        assert x.label_arrival_clock.max()<rr.deployment_launch_clock
        assert np.all(x.arrival_time<=x.deadline)
    traces=pd.read_csv(a/'query_trace.csv',keep_default_na=False)
    current=traces[traces.policy.str.startswith('audit_')]
    joined=current.merge(r[['seed','condition','response_type','audit_label_latest_clock','deployment_launch_clock']],on=['seed','condition','response_type'],validate='many_to_one')
    assert np.all(joined.audit_label_latest_clock < joined.global_cutoff_clock)
    assert np.all(joined.global_cutoff_clock < joined.global_arrival_clock)
    assert np.all(joined.global_arrival_clock <= joined.global_deadline_clock)
    assert np.all(joined.global_deadline_clock < joined.global_target_clock)
    prim=pd.read_csv(a/'primary_comparisons.csv');assert len(prim)==20
    independent=[]
    for _,r in prim.iterrows():
        sl=f[f.condition.eq(r.condition)&f.response_type.eq(r.response_type)&f.budget_per_case.eq(r.budget_per_case)&f.price.eq(r.price)]
        x=sl[sl.policy.eq(r.candidate)].sort_values('seed').total_objective_mse_plus_price.to_numpy();y=sl[sl.policy.eq(r.reference)].sort_values('seed').total_objective_mse_plus_price.to_numpy()
        np.testing.assert_allclose(np.mean(x-y),r.difference,rtol=0,atol=1e-12)
        p=ttest_rel(x,y).pvalue if np.std(x-y)>1e-15 else (1. if abs(np.mean(x-y))<1e-15 else 0.)
        np.testing.assert_allclose(p,r.p_unadjusted,rtol=1e-8,atol=1e-12);independent.append(True)
    tests=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(HERE),'-p','test_methods.py','-v'],capture_output=True,text=True)
    (HERE/'TESTS_FINAL.log').write_text(tests.stdout+tests.stderr);assert tests.returncode==0
    checks.update(rows=len(f),primary_recomputed=len(independent),budget_reconciled=True,receipt_dedup_recomputed=True,label_maturity_checked=True,absolute_selection_chronology_checked=True,deadline_checked=True,unit_tests_passed=True,
        source_hash_equal=json.loads((a/'RUN_START.json').read_text())['source_sha256']==json.loads((b/'RUN_START.json').read_text())['source_sha256'])
    assert checks['source_hash_equal'];(HERE/'VERIFICATION.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
