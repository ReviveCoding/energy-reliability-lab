#!/usr/bin/env python3
"""Check completed tables without rerunning model fitting."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results"/"results.json")
    args=parser.parse_args()
    result=json.loads(args.results.read_text())
    checks={}
    m=pd.DataFrame(result["market"]["rows"])
    s=pd.DataFrame(result["signal"]["rows"])
    n=len(result["seeds"])
    checks["market_row_count"]=len(m)
    checks["signal_row_count"]=len(s)
    assert len(m)==19*2*n
    assert len(s)==10*4*n
    assert not m.duplicated(["dataset","seed","method"]).any()
    assert not s.duplicated(["scenario","seed","method"]).any()
    assert m.groupby(["dataset","method"]).size().eq(n).all()
    assert s.groupby(["scenario","method"]).size().eq(n).all()
    base=m[m.method=="anchor_selected"].set_index(["dataset","seed"])
    for _,r in m.iterrows():
        if ("_state_" in r.method or "_common_" in r.method) and not any(
                r[g]>0 for g in ("gamma_fresh","gamma_delayed","gamma_unavailable")):
            assert abs(r.weighted_mse-base.loc[(r.dataset,r.seed),"weighted_mse"])<1e-14
    checks["market_zero_gamma_fallback_verified"]=True
    raw=s[s.method=="raw_equal_grid"].set_index(["scenario","seed"])
    joint=s[s.method=="joint_equal_grid"].set_index(["scenario","seed"])
    checks["raw_joint_max_final_score_difference"]=float(
        np.max(np.abs(raw[["log_score","brier","ordered_crps"]]-joint[["log_score","brier","ordered_crps"]]).to_numpy()))
    assert checks["raw_joint_max_final_score_difference"]<1e-12
    for method in ("raw_equal_grid","joint_equal_grid","coherent_generative"):
        assert s[s.method==method].groupby("seed").log_score.agg(lambda x:x.max()-x.min()).max()<1e-12
    for _,r in s[s.method.str.startswith("soft_")].iterrows():
        if r.lambda_prior==0:
            assert abs(r.log_score-raw.loc[(r.scenario,r.seed),"log_score"])<1e-12
    checks["signal_zero_prior_penalty_fallback_verified"]=True
    hard=s[s.method.isin(["hard_supplied","hard_calibrated_before_issue"])]
    checks["maximum_hard_coherence_error"]=float(hard.issued_prior_coherence_error.max())
    checks["maximum_probability_normalization_error"]=float(s.normalization_error.max())
    checks["minimum_positive_support"]=float(s.minimum_probability.min())
    checks["maximum_soft_dual_gradient_error"]=float(s.maximum_soft_dual_gradient_error.max())
    assert checks["maximum_hard_coherence_error"]<2e-11
    assert checks["maximum_probability_normalization_error"]<1e-10
    assert checks["minimum_positive_support"]>0
    assert checks["maximum_soft_dual_gradient_error"]<2e-6
    checks["all_checks_passed"]=True
    target=args.results.parent/"audit_checks.json"
    target.write_text(json.dumps(checks,indent=2)+"\n")
    print(json.dumps(checks,indent=2))


if __name__=="__main__":
    main()
