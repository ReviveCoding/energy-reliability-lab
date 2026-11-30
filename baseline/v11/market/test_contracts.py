import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import json
import numpy as np
from pathlib import Path
from methods import gate_scale,weekly_features,split_stage

def run():
    rng=np.random.default_rng(993711);n=1000
    y=rng.uniform(0,4,n);base=rng.uniform(0,4,n);end=rng.uniform(0,4,n);d=end-base
    a=rng.uniform(0,1,n);r=np.clip((y-base)/d,0,1)
    # Check the exact pointwise equivalence used to train the input router.
    constant=abs(y-base)-abs(d)*abs(r)
    np.testing.assert_allclose(abs(y-(base+a*d)),abs(d)*abs(a-r)+constant,atol=2e-14)
    cfg={'path_probabilities':[.85,.05,.05,.05]}
    b=np.broadcast_to(y,(4,n));proposal=b+.1
    g,logs=gate_scale(b,proposal,y,np.arange(n),cfg)
    assert g==0.
    origins=np.arange(144,2500);x=np.zeros((4,len(origins),16));x[:,:,0]=origins;x[:,:,2]=origins-144
    data=dict(origins=origins,X=x);w=weekly_features(data)
    valid=origins>=1152
    np.testing.assert_array_equal(w[valid,0],origins[valid]-1008)
    assert np.all(w[~valid,2]==0)
    try:split_stage({'origins':np.arange(100)},dict(gate=np.arange(40,80),select=np.arange(20,40),test=np.arange(80,100)),{'horizon_purge':5})
    except AssertionError:pass
    else:raise AssertionError('unpurged boundary accepted')
    result=dict(passed=True,tests=['native_MAE_router_identity','harmful_gate_returns_exact_zero','weekly_feature_uses_only_past_load','unpurged_boundary_rejected'])
    print(json.dumps(result));return result
if __name__=='__main__':run()
