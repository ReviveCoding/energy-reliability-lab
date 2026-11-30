"""Compare the new harness's reference against the original v12 study runner."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from methods import ROOT, v12


def main():
    artifacts=ROOT/'artifacts/v14/device'
    seed=json.loads((ROOT/'config/v14_seed_registry.json').read_text())['deviceguard_sense']['development'][0]
    cfg=json.loads((ROOT/'baseline/v12/deviceguard/protocol.json').read_text())
    cfg['study']['budget_units_per_case']=[.5]
    cfg['study']['prices_per_unit']=[.02]
    cfg['v12']['policies']=['anchor_monitor_horizon']
    original=pd.DataFrame(v12.study_seed(seed,cfg)['per_seed'])
    existing=pd.read_csv(artifacts/'development/checkpoints'/str(seed)/'per_seed.csv.gz',keep_default_na=False)
    existing=existing[existing.policy=='anchor_monitor_horizon']
    keys=['condition','response_type']
    original=original.set_index(keys).sort_index()
    existing=existing.set_index(keys).sort_index()
    assert original.index.equals(existing.index)
    numeric=['mse_mean','mse_normal','mse_stale','mse_missing','total_actual_cost',
             'total_objective_mse_plus_price','monitor_requested','monitor_rows_used','monitor_label_cost']
    maximum=0.
    for name in numeric:
        maximum=max(maximum,float(np.max(np.abs(original[name].to_numpy()-existing[name].to_numpy()))))
        np.testing.assert_allclose(original[name],existing[name],rtol=1e-13,atol=1e-13)
    assert original.decision_sha256.tolist()==existing.decision_sha256.tolist()
    report=dict(passed=True,seed=seed,response_condition_cells=len(original),
                exact_decision_hash_match=True,maximum_absolute_numeric_difference=maximum,
                original='baseline/v12/deviceguard/methods.py::study_seed',
                changed_reference_grid_only=dict(budgets=[.5],prices=[.02],policies=['anchor_monitor_horizon']),
                baseline_source_modified=False)
    (artifacts/'reference_equivalence.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
