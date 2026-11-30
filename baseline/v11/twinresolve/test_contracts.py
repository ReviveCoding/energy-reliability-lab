import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import json
import numpy as np
from methods import oldcore,olddata,projected,pinball,offset_objective,online_offsets,feature_matrix,fit_offsets

def run():
    rng=np.random.default_rng(994711);n=180;y=rng.normal(size=n);base=np.sort(rng.normal(size=(n,2)),axis=1)
    score=base[:,1]-base[:,0]+10*np.maximum(base[:,0]-y,0)+10*np.maximum(y-base[:,1],0)
    np.testing.assert_allclose(score,10*pinball(y,base).sum(1),atol=2e-14)
    z=np.column_stack([np.ones(n),rng.normal(size=(n,2))]);sd=rng.uniform(.4,1.2,n);sup=np.full(n,-np.inf);beta=rng.normal(0,.05,6)
    value,grad=offset_objective(beta,base,sd,z,y,sup,.1,.6)
    h=1e-6;finite=[]
    for j in range(6):
        plus=beta.copy();minus=beta.copy();plus[j]+=h;minus[j]-=h
        finite.append((offset_objective(plus,base,sd,z,y,sup,.1,.6)[0]-offset_objective(minus,base,sd,z,y,sup,.1,.6)[0])/(2*h))
    np.testing.assert_allclose(grad,finite,rtol=2e-6,atol=1e-8)
    raw=np.array([[-1.,2.],[3.,1.],[-2.,-1.]])
    np.testing.assert_array_equal(projected(raw,np.zeros(3)),np.array([[0.,2.],[1.,3.],[0.,0.]]))
    # Changing units multiplies the native loss and the penalty together.
    v2,g2=offset_objective(beta,base*1000,sd*1000,z,y*1000,sup,.1*1000,.6)
    np.testing.assert_allclose(v2,1000*value,rtol=1e-12);np.testing.assert_allclose(g2,1000*grad,rtol=1e-12)
    n=320;y=rng.normal(.3,1,n);base=np.tile([-1.28,1.28],(n,1));sd=np.ones(n);z=np.ones((n,1));sup=np.full(n,-np.inf)
    cfg=dict(calibration_window=256,release_lags=[2,8,24],warmup_origins=24,calibration_minimum=64,offset_refit_period=24,offset_cap=.6)
    a,logs=online_offsets(base,sd,z,y,sup,cfg,.1)
    poisoned=y.copy();cut=220;poisoned[cut-24+1:]+=20
    b,_=online_offsets(base,sd,z,poisoned,sup,cfg,.1)
    np.testing.assert_array_equal(a[:cut+1],b[:cut+1]);assert not np.array_equal(a[cut+1:],b[cut+1:])
    np.testing.assert_array_equal(a[:111],base[:111])
    assert all(r['latest_matured_issue']+24<=r['clock'] and r['earliest_matured_issue']>=24 for r in logs)
    assert all(r['objective']<=r['zero_objective']+1e-10 for r in logs)
    assert '/v10/twinresolve/' in oldcore.__file__ and '/v10/twinresolve/' in olddata.__file__
    result=dict(passed=True,tests=['pinball_interval_score_identity','analytic_gradient','physical_support_and_order','native_unit_scaling',
      'unmatured_target_poison_invariance','later_outcome_really_changes_later_fit','cold_start_zero','maturity_and_issued_history','optimizer_zero_fallback','frozen_v10_imports'],n_tests=10)
    print(json.dumps(result));return result
if __name__=='__main__':run()
