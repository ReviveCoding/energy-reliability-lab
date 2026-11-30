"""Run the locked, fixed-total-cost Physical v3 pilot in a fresh directory."""
from __future__ import annotations
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v]="1"
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import time
import traceback
import unittest
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm, t
from threadpoolctl import threadpool_info
import core
import reference_v1 as ref
import test_invariants

HERE=Path(__file__).resolve().parent
METRICS=["response_mae_kwh", "response_mse_kwh2", "trajectory_mae_kwh",
         "operating_violation_rate", "capacity_violation_rate", "increment_violation_rate"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, np.generic): return clean(x.item())
    if isinstance(x, float) and not np.isfinite(x): return None
    return x


def rng(cfg, seed, stream):
    return np.random.default_rng(np.random.SeedSequence([cfg["seed_entropy"], seed, stream]))


def cost_rows(seed, mechanism, budget, method, stages):
    rows=[]
    for stage, ids in stages.items():
        rows.extend({"seed": seed, "mechanism": mechanism, "total_budget": budget,
                     "method": method, "stage": stage, "observation_id": str(obs),
                     "physical_rollouts": 2} for obs in ids)
    ids=[row["observation_id"] for row in rows]
    if len(ids)!=len(set(ids)):
        raise AssertionError("A method counted an observation twice")
    if len(rows)!=budget:
        raise AssertionError(f"Wrong observation cost: {method}, {len(rows)} != {budget}")
    return rows


def run_seed(cfg, seed):
    sigma=cfg["pair_noise_std_kwh"]
    _,_,_,_,ns=ref.anchor_system()
    bank=ref.make_bank(rng(cfg, seed, 10), cfg["candidate_pairs"])
    design=ref.make_bank(rng(cfg, seed, 11), cfg["unlabeled_design_pairs"])
    x,a=core.response_basis(bank,ns)
    xd,ad=core.response_basis(design,ns)
    gamma,orthogonality=core.residualize(xd,ad)
    initial=rng(cfg,seed,12).choice(len(bank.s0),2,replace=False)
    maximum=max(cfg["total_budgets"])
    selections={"old": core.select_ted(x,xd,maximum,initial,sigma),
                "area": core.select_ted(np.column_stack([x,a]),np.column_stack([xd,ad]),maximum,initial,sigma)}
    max_part=maximum//3
    admission_bank=ref.make_bank(rng(cfg,seed,13),max_part)
    xa,aa=core.response_basis(admission_bank,ns)
    witness_name,witness,witness_design=core.select_diagnostic(ns,sigma,cfg["witness_margin"])
    xw,aw=core.response_basis(witness,ns)
    observation_noise=rng(cfg,seed,14).normal(0,sigma,len(bank.s0))
    diagnostic_noise=rng(cfg,seed,15).normal(0,sigma,max_part)
    admission_noise=rng(cfg,seed,16).normal(0,sigma,max_part)
    rows, audit, query_rows, costs, fitted, witness_rows=[],[],[],[],[],[]
    deployment=[]
    for name,strength in cfg["mechanisms"].items():
        # Selectors used no responses. Only the union of queried candidates is revealed.
        union=np.unique(np.r_[selections["old"],selections["area"]])
        observed=np.full(len(bank.s0),np.nan)
        observed[union]=core.residual_response(core.subset(bank,union),strength)+observation_noise[union]
        witness_truth=float(core.residual_response(witness,strength)[0])
        diagnostic=witness_truth+diagnostic_noise
        admission_y=core.residual_response(admission_bank,strength)+admission_noise
        for selector,ids in selections.items():
            for order,idx in enumerate(ids,1):
                query_rows.append({"seed":seed,"mechanism":name,"selector":selector,
                                   "query_rank":order,"observation_id":f"general:{idx}",
                                   "observed_residual_kwh":float(observed[idx])})
        for j,value in enumerate(diagnostic):
            query_rows.append({"seed":seed,"mechanism":name,"selector":"diagnostic",
                               "query_rank":j+1,"observation_id":f"diagnostic:{j}",
                               "observed_residual_kwh":float(value)})
        for j,value in enumerate(admission_y):
            query_rows.append({"seed":seed,"mechanism":name,"selector":"admission",
                               "query_rank":j+1,"observation_id":f"admission:{j}",
                               "observed_residual_kwh":float(value)})
        for budget in cfg["total_budgets"]:
            part=budget//3
            fit_ids=selections["old"][:part]
            # Diagnostic observations may also fit the new coefficient. Admission labels never fit.
            sx=np.vstack([x[fit_ids],np.repeat(xw,part,axis=0)])
            sa=np.r_[a[fit_ids],np.repeat(aw,part)]
            sy=np.r_[observed[fit_ids],diagnostic[:part]]
            old=core.fit_old(sx,sy,sigma)
            candidates={penalty:core.fit_area(sx,sa,sy,sigma,gamma,penalty)
                        for penalty in cfg["new_direction_penalties"]}
            base_prediction=core.predict_response(old,xa[:part],aa[:part])
            candidate_predictions={penalty:core.predict_response(model,xa[:part],aa[:part])
                                   for penalty,model in candidates.items()}
            chosen,admission_records=core.admission(candidate_predictions,base_prediction,
                admission_y[:part],cfg["admission_family_alpha"],cfg["practical_mse_margin_kwh2"])
            detection=core.diagnose(diagnostic[:part],sigma,cfg["diagnostic_alpha"])
            default=cfg["default_new_direction_penalty"]
            methods={
                "old_split":old,
                "always_area_split":candidates[default],
                "detect_only_area":candidates[default] if detection["diagnostic_detected"] else old,
                "admit_only_area":candidates[chosen] if chosen is not None else old,
                "detect_admit_area":candidates[chosen] if detection["diagnostic_detected"] and chosen is not None else old,
            }
            for candidate in admission_records:
                audit.append({"seed":seed,"mechanism":name,"total_budget":budget,
                              "n_admission_pairs":part,"selected_penalty":chosen,
                              "practical_margin_kwh2":cfg["practical_mse_margin_kwh2"],
                              **detection,**candidate})
            old_ids,area_ids=selections["old"][:budget],selections["area"][:budget]
            methods.update({
                "old_all_fit":core.fit_old(x[old_ids],observed[old_ids],sigma),
                "area_all_fit":core.fit_area(x[area_ids],a[area_ids],observed[area_ids],sigma,gamma,1.0),
                "residual_shrink_all_fit":core.fit_area(x[area_ids],a[area_ids],observed[area_ids],sigma,gamma,default),
                "graybox_all_fit":core.fit_gray(core.gray_response_basis(core.subset(bank,old_ids)),
                                               observed[old_ids],sigma,x.shape[1]),
                "frozen_base":core.Fitted("old",np.zeros(x.shape[1])),
            })
            split_stages={"diagnostic_and_fit":[f"diagnostic:{j}" for j in range(part)],
                          "fit":[f"general:{j}" for j in fit_ids],
                          "admission":[f"admission:{j}" for j in range(part)]}
            for method,model in methods.items():
                is_split=method in {"old_split","always_area_split","detect_only_area","admit_only_area","detect_admit_area"}
                is_frozen=method=="frozen_base"
                if not is_frozen:
                    stages=split_stages if is_split else {"fit":[f"general:{j}" for j in
                        (area_ids if method in {"area_all_fit","residual_shrink_all_fit"} else old_ids)]}
                    costs.extend(cost_rows(seed,name,budget,method,stages))
                metadata={"seed":seed,"mechanism":name,"strength":strength,"total_budget":budget,
                          "method":method,"n_observed_pairs":0 if is_frozen else budget,
                          "n_physical_rollouts":0 if is_frozen else 2*budget,
                          "n_diagnostic_pairs":part if is_split else 0,
                          "n_fit_only_pairs":part if is_split else (0 if is_frozen else budget),
                          "n_admission_pairs":part if is_split else 0,
                          "n_target_labels":0,"area_active":model.kind=="area",
                          "selected_penalty":model.new_penalty,
                          "diagnostic_detected":detection["diagnostic_detected"] if is_split else None,
                          "admission_passed":chosen is not None if is_split else None,
                          "witness":witness_name}
                deployment.append((metadata,model))
                fitted.append({**metadata,"old_weights":model.old_weights.tolist(),
                               "area_weight":model.area_weight,
                               "gray_weights":None if model.gray_weights is None else model.gray_weights.tolist()})
            z=norm.ppf(1-cfg["diagnostic_alpha"]/2)
            nc=abs(witness_truth)*np.sqrt(part)/sigma
            witness_rows.append({"seed":seed,"mechanism":name,"strength":strength,
                                 "total_budget":budget,"witness":witness_name,
                                 "true_effect_kwh":witness_truth,
                                 "analytic_power":float(norm.cdf(-z-nc)+norm.sf(z-nc)),
                                 **detection})
    # These test variables first exist after every fit and admission decision for this seed.
    test=ref.make_bank(rng(cfg,seed,30),cfg["test_pairs_per_cell"])
    cells=core.factorial_banks(test)
    for metadata,model in deployment:
        for cell,(test_bank,degraded) in cells.items():
            rows.append({**metadata,"cell":cell,
                         **core.evaluate(test_bank,metadata["strength"],degraded,model,ns)})
    design_audit={"seed":seed,"residualization":orthogonality,"gamma":gamma.tolist(),
                  "witness_candidates":witness_design,"selected_witness":witness_name,
                  "candidate_selection_used_outcomes":False,
                  "test_created_after_all_decisions":True}
    return rows,audit,query_rows,costs,fitted,witness_rows,design_audit


def summarize(x):
    x=np.asarray(x,dtype=float)
    n=len(x);mean=float(np.mean(x));sd=float(np.std(x,ddof=1)) if n>1 else 0.0
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else float("nan")
    return {"n":n,"mean":mean,"std":sd,"t95_lower":mean-half,"t95_upper":mean+half}


def aggregate(frame):
    rows=[]
    groups=["mechanism","total_budget","cell","method"]
    for keys,g in frame.groupby(groups,sort=True):
        for metric in METRICS:
            rows.append(dict(zip(groups,keys))|{"metric":metric}|summarize(g[metric]))
    return pd.DataFrame(rows)


def paired(frame,cfg):
    rows=[]
    for keys,g in frame.groupby(["mechanism","total_budget","cell"],sort=True):
        for method,control in cfg["paired_contrasts"]:
            a=g[g.method==method].set_index("seed")
            b=g[g.method==control].set_index("seed")
            if set(a.index)!=set(b.index):raise AssertionError("Unmatched seeds")
            for metric in METRICS:
                delta=(a[metric]-b[metric]).sort_index().to_numpy()
                summary=summarize(delta)
                rows.append(dict(zip(["mechanism","total_budget","cell"],keys))|
                            {"method":method,"control":control,"metric":metric,
                             "mean_difference":summary.pop("mean"),**summary,
                             "wins":int(np.sum(delta < -1e-12)),"ties":int(np.sum(abs(delta)<=1e-12)),
                             "losses":int(np.sum(delta > 1e-12))})
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads((HERE/"protocol.json").read_text())
    lock=json.loads((HERE/"protocol_lock.json").read_text())
    if sha(HERE/"protocol.json")!=lock["protocol_sha256"]:raise RuntimeError("Protocol hash mismatch")
    for file,digest in lock["implementation_sha256"].items():
        if sha(HERE/file)!=digest:raise RuntimeError(f"Source hash mismatch: {file}")
    if args.output.exists():raise FileExistsError("Choose a fresh output directory")
    args.output.mkdir(parents=True)
    start={"started_utc":datetime.now(timezone.utc).isoformat(),"protocol":cfg,"lock":lock}
    (args.output/"RUN_START.json").write_text(json.dumps(start,indent=2))
    clock=time.perf_counter()
    try:
        buffer=io.StringIO()
        tests=unittest.TextTestRunner(stream=buffer,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_invariants))
        (args.output/"invariant_tests.txt").write_text(buffer.getvalue())
        if not tests.wasSuccessful():raise RuntimeError("Pre-run invariant tests failed")
        accumulated=[[] for _ in range(7)]
        for seed in cfg["seeds"]:
            values=run_seed(cfg,seed)
            for i,value in enumerate(values):
                accumulated[i].extend(value if isinstance(value,list) else [value])
            print(f"seed {seed} completed: {len(values[0])} deployment rows",flush=True)
        rows,audit,queries,costs,fitted,witness,design=accumulated
        frame=pd.DataFrame(rows)
        costframe=pd.DataFrame(costs)
        if not (frame.true_operating_violation_rate==0).all():raise AssertionError("Teacher violates operating range")
        if frame.anchor_max_change_kwh.max()>1e-10:raise AssertionError("Hard anchor changed")
        gray=frame[frame.method=="graybox_all_fit"]
        if gray[["operating_violation_rate","capacity_violation_rate","increment_violation_rate"]].to_numpy().max()>0:
            raise AssertionError("Constrained gray-box violates its known envelope")
        selections=frame[frame.cell=="matched"].drop(columns=["cell"]+METRICS+
            ["anchor_max_change_kwh","true_operating_violation_rate"])
        artifacts={"per_seed.csv":frame,"aggregate.csv":aggregate(frame),"paired.csv":paired(frame,cfg),
                   "admission_audit.csv":pd.DataFrame(audit),"query_ledger.csv":pd.DataFrame(queries),
                   "observation_cost_ledger.csv":costframe,"selection_rows.csv":selections,
                   "witness_diagnostics.csv":pd.DataFrame(witness)}
        for name,data in artifacts.items():data.to_csv(args.output/name,index=False)
        (args.output/"fitted_models.json").write_text(json.dumps(clean(fitted),indent=2))
        (args.output/"design_audit.json").write_text(json.dumps(clean(design),indent=2))
        summary={"status":"completed","started_utc":start["started_utc"],
                 "finished_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":time.perf_counter()-clock,
                 "protocol_sha256":lock["protocol_sha256"],"tests_passed":tests.testsRun,
                 "per_seed_rows":len(frame),"unique_model_selections":len(selections),
                 "original_anchor_max_change_kwh":float(frame.anchor_max_change_kwh.max()),
                 "environment":{"python":platform.python_version(),"numpy":np.__version__,
                     "pandas":pd.__version__,"scipy":scipy.__version__,"threadpools":threadpool_info()},
                 "interpretation":["All fitting, diagnosis and admission data are source-only; no target-label access",
                     "All nonfrozen arms use the same total pair budget; split arms reserve one third for admission",
                     "Exact normal diagnostic is conditional on known pair-level Gaussian noise and old-null witness",
                     "Student-t admission is a multiplicity-aware approximation, not a distribution-free guarantee",
                     "The three mechanisms share draws within a seed; budgets and deployment cells are dependent",
                     "Gray-box bounds are conditional on known efficiency envelope and feasible test control design",
                     "Legacy anchors remain exactly preserved, including their documented operating-limit exceptions"],
                 "post_test_tuning":False,"invalidated_completed_runs":[]}
        (args.output/"summary.json").write_text(json.dumps(clean(summary),indent=2))
        hashes={p.name:sha(p) for p in sorted(args.output.iterdir()) if p.is_file()}
        (args.output/"artifact_hashes.json").write_text(json.dumps(hashes,indent=2))
        print(json.dumps({k:summary[k] for k in ["status","tests_passed","per_seed_rows","elapsed_seconds"]}),flush=True)
    except Exception as exc:
        (args.output/"failure.json").write_text(json.dumps({"error":repr(exc),"traceback":traceback.format_exc()},indent=2))
        raise


if __name__=="__main__":main()
