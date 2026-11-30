"""Rerun one existing development seed through the untouched v11 generator."""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys
sys.dont_write_bytecode=True
import json
import numpy as np,pandas as pd
from methods import HERE,v11
from analysis import read_csv,dump,KEYS

def main():
    c=json.loads((HERE/'protocol.json').read_text());seed=c['development_seeds'][0]
    old=pd.DataFrame(v11.study_seed(seed,c)['per_seed'])
    new=read_csv(HERE/'development/checkpoints'/str(seed)/'per_seed.csv')
    policies=['none','sensitivity_optional','audit_gate_mean','conditional_adaptive_monitor']
    old=old[old.policy.isin(policies)].set_index(KEYS).sort_index()
    new=new[new.policy.isin(policies)].set_index(KEYS).sort_index()
    assert old.index.equals(new.index) and len(old)==240
    columns=['mse_mean','purchases','actual_deployment_cost','upfront_total_cost','total_actual_cost',
        'price_component','total_objective_mse_plus_price','monitor_extra_query_cost','monitor_label_cost',
        'monitor_requested','monitor_rows_used','monitor_pending','monitor_query_overlap','deployment_launch_clock']
    errors={name:float(np.max(np.abs(old[name].to_numpy()-new[name].to_numpy()))) for name in columns}
    assert max(errors.values())<1e-12
    result=dict(passed=True,seed=seed,compared_rows=240,policies=policies,max_absolute_errors=errors,
        untouched_v11_generator=True,all5conditions3responses4price_budget_settings=True,
        extra_performance_seeds=0,purpose='Verify inherited reference arms were not changed by v12 integration.')
    dump(HERE/'REFERENCE_EQUIVALENCE.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
