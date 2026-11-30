"""Read-only verification of the delivered Physical v3 records."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd


def verify(directory):
    here=Path(__file__).resolve().parent
    root=Path(directory)
    config=json.loads((here/"protocol.json").read_text())
    lock=json.loads((here/"protocol_lock.json").read_text())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(here/"protocol.json")==lock["protocol_sha256"]
    for name,digest in lock["implementation_sha256"].items():assert sha(here/name)==digest
    assert sha(here/"reference_v1.py")==sha(here.parents[1]/"v2/physical/original_reference.py")
    for name,digest in json.loads((root/"artifact_hashes.json").read_text()).items():assert sha(root/name)==digest
    data=pd.read_csv(root/"per_seed.csv")
    cost=pd.read_csv(root/"observation_cost_ledger.csv")
    audit=pd.read_csv(root/"admission_audit.csv")
    witness=pd.read_csv(root/"witness_diagnostics.csv")
    selection=pd.read_csv(root/"selection_rows.csv")
    expected=len(config["seeds"])*len(config["mechanisms"])*len(config["total_budgets"])*len(config["cells"])*len(config["methods"])
    assert len(data)==expected
    key=["seed","mechanism","total_budget","cell","method"]
    assert not data.duplicated(key).any()
    metrics=["response_mae_kwh","response_mse_kwh2","trajectory_mae_kwh","operating_violation_rate",
             "capacity_violation_rate","increment_violation_rate","anchor_max_change_kwh"]
    assert np.isfinite(data[metrics]).all().all()
    assert (data.n_target_labels==0).all()
    assert data.anchor_max_change_kwh.max()<1e-10
    assert (data.true_operating_violation_rate==0).all()
    assert (data.loc[data.method=="graybox_all_fit",["operating_violation_rate","capacity_violation_rate","increment_violation_rate"]]==0).all().all()
    costs_checked=0
    for keys,group in cost.groupby(["seed","mechanism","total_budget","method"]):
        assert len(group)==keys[2]
        assert group.observation_id.nunique()==len(group)
        assert group.physical_rollouts.sum()==2*keys[2]
        fit=set(group[group.stage.isin(["fit","diagnostic_and_fit"])].observation_id)
        admission=set(group[group.stage=="admission"].observation_id)
        assert fit.isdisjoint(admission)
        costs_checked+=1
    assert len(selection)==expected//len(config["cells"])
    assert costs_checked==len(selection[selection.method!="frozen_base"])
    for keys,group in audit.groupby(["seed","mechanism","total_budget"]):
        assert set(group.penalty)==set(config["new_direction_penalties"])
        assert (group.accepted==(group.upper_mse_difference < -group.practical_margin_kwh2)).all()
        chosen=selection[(selection.seed==keys[0])&(selection.mechanism==keys[1])&(selection.total_budget==keys[2])]
        both=chosen[chosen.method=="detect_admit_area"].iloc[0]
        assert bool(both.area_active)==bool(group.diagnostic_detected.iloc[0] and group.accepted.any())
    assert witness[witness.mechanism=="no_order_effect"].true_effect_kwh.abs().max()<1e-12
    run_start=json.loads((root/"RUN_START.json").read_text())["started_utc"]
    assert lock["locked_at_utc"]<run_start
    summary=json.loads((root/"summary.json").read_text())
    assert summary["post_test_tuning"] is False
    return {"status":"passed","per_seed_rows":len(data),"unique_model_decisions":len(selection),
            "cost_checked_methods":costs_checked,"cost_ledger_rows":len(cost),
            "source_hashes_match":True,"original_reference_hash_matches_v2":True,
            "admission_fit_disjoint":True,"hard_anchors_preserved":True,
            "pre_run_lock_precedes_main":True,"invariant_tests_passed":summary["tests_passed"]}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results")
    args=parser.parse_args()
    print(json.dumps(verify(args.output),indent=2))
