"""Reproducible Physical v2 experiment. No test-driven model selection.

Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
     python -B run.py --output results
"""
from __future__ import annotations
import os
for _thread_var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_var]="1"
import argparse
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import time
import unittest
import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm,t
from threadpoolctl import threadpool_info
import model
import original_reference as ref
import test_invariants


HERE=Path(__file__).resolve().parent
METRICS=["response_mae_kwh","response_mse_kwh2","trajectory_mae_kwh",
         "raw_capacity_violation_rate","raw_operating_violation_rate",
         "increment_envelope_violation_rate","anchor_max_change_kwh","shrink_lambda"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value


def rng(config,seed,component):
    return np.random.default_rng(np.random.SeedSequence([config["seed_entropy"],seed,component]))


def summarize(values):
    x=np.asarray(values,dtype=float)
    n=len(x);mean=float(x.mean());sd=float(x.std(ddof=1)) if n>1 else 0.0
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else float("nan")
    return {"n":n,"mean":mean,"std":sd,"t95_lower":mean-half,"t95_upper":mean+half}


def aggregates(frame):
    out=[]
    for keys,g in frame.groupby(["cell","fit_budget","method"],sort=True):
        for metric in METRICS:
            out.append(dict(zip(["cell","fit_budget","method"],keys))|
                       {"metric":metric}|summarize(g[metric]))
    return pd.DataFrame(out)


def paired(frame,config):
    pairs=list(config["outcomes"]["predeclared_contrasts"])
    pairs += [[method,"frozen_base"] for method in sorted(set(frame.method)-{"frozen_base"})]
    result=[]
    for (cell,budget),g in frame.groupby(["cell","fit_budget"]):
        for method,comparator in pairs:
            p=g[g.method==method].set_index("seed")
            b=g[g.method==comparator].set_index("seed")
            if set(p.index)!=set(b.index):raise AssertionError("Unmatched seed pair")
            for metric in ("response_mae_kwh","response_mse_kwh2","trajectory_mae_kwh"):
                delta=(p[metric]-b[metric]).sort_index().to_numpy()
                stats=summarize(delta)
                result.append({"cell":cell,"fit_budget":int(budget),"method":method,
                    "comparator":comparator,"metric":metric,"mean_difference":stats.pop("mean"),
                    **stats,"wins":int((delta < -1e-12).sum()),
                    "ties":int((np.abs(delta)<=1e-12).sum()),
                    "losses":int((delta > 1e-12).sum())})
    return pd.DataFrame(result)


def run_seed(config,seed):
    ec,cc=config["experiment"],config["calibration"]
    _,_,_,_,ns=ref.anchor_system()
    divisor=ec["area_feature_divisor"];sigma=ec["observation_noise_std_kwh"]
    candidates=ref.make_bank(rng(config,seed,10),ec["candidate_pairs"])
    design=ref.make_bank(rng(config,seed,11),ec["design_pairs"])
    x={kind:model.response_basis(candidates,ns,kind,divisor)
       for kind in ("original","area","area_only")}
    xd={kind:model.response_basis(design,ns,kind,divisor) for kind in x}
    # Preassigned common response noise; selector APIs receive no response array.
    observed=ref.response_residual(candidates)+rng(config,seed,12).normal(0,sigma,len(candidates.s0))
    start=rng(config,seed,13).choice(len(candidates.s0),ec["shared_query_start_count"],replace=False)
    selection={}
    for selector,kind in (("uniform","original"),("original_ted","original"),("area_ted","area")):
        selection[selector]=model.select_queries(x[kind],xd[kind],max(ec["query_budgets"]),
            start,selector,rng(config,seed,14),sigma)
    query_rows=[]
    for selector,ids in selection.items():
        for step,idx in enumerate(ids,1):
            query_rows.append({"seed":seed,"selector":selector,"query":step,
                "candidate_index":int(idx),"observed_residual_kwh":float(observed[idx])})

    fitted={}
    for spec in ec["fit_models"]:
        for budget in ec["query_budgets"]:
            ids=selection[spec["selector"]][:budget]
            weights=ref.ridge_fit(x[spec["basis"]][ids],observed[ids],sigma,ec["ridge_prior_precision"])
            fitted[(spec["method"],budget)]=(spec["basis"],weights)

    # Independent calibration streams. These decisions are frozen before test generation.
    source_cal=ref.make_bank(rng(config,seed,20),cc["source_pairs"])
    source_r=ref.response_residual(source_cal)+rng(config,seed,21).normal(
        0,cc["observation_noise_std_kwh"],cc["source_pairs"])
    target_base=ref.make_bank(rng(config,seed,22),cc["target_pairs_per_cell"])
    target_cals=model.factorial_banks(target_base)
    target_noise=rng(config,seed,23).normal(0,cc["observation_noise_std_kwh"],cc["target_pairs_per_cell"])
    decisions={};cal_rows=[]
    for arm in cc["arms"]:
        cells=["source"] if arm["calibration_domain"]=="source" else ec["cells"]
        for cell in cells:
            if cell=="source":
                cal_bank,cal_residual=source_cal,source_r
            else:
                cal_bank,degraded=target_cals[cell]
                cal_residual=ref.response_residual(cal_bank,degraded)+target_noise
            for budget in ec["query_budgets"]:
                kind,weights=fitted[(arm["parent"],budget)]
                h=model.response_basis(cal_bank,ns,kind,divisor)@weights
                decision=model.calibrate_mse_guard(h,cal_residual,cc["lambda_grid"],cc["family_alpha"])
                decisions[(arm["method"],budget,cell)]=decision
                for row in decision.rows:
                    cal_rows.append({"seed":seed,"method":arm["method"],"fit_budget":budget,
                        "calibration_cell":cell,"n_calibration_pairs":len(cal_residual),
                        "selected_lambda":decision.shrink,**row})

    # No test variables existed while any model or lambda above was chosen.
    test_base=ref.make_bank(rng(config,seed,30),ec["test_pairs_per_cell"])
    test_cells=model.factorial_banks(test_base)
    result=[];witness_predictions=[];weight_rows=[]
    methods=[s["method"] for s in ec["fit_models"]]+[a["method"] for a in cc["arms"]]+["frozen_base"]
    for cell,(bank,degraded) in test_cells.items():
        for budget in ec["query_budgets"]:
            for method_name in methods:
                cal_domain="none";cal_pairs=0;upper=None
                if method_name=="frozen_base":
                    kind="original";weights=np.zeros(ns.shape[1]);shrink=0.0;fit_pairs=0
                elif any(a["method"]==method_name for a in cc["arms"]):
                    arm=next(a for a in cc["arms"] if a["method"]==method_name)
                    kind,weights=fitted[(arm["parent"],budget)]
                    cal_domain=arm["calibration_domain"]
                    cal_cell="source" if cal_domain=="source" else cell
                    decision=decisions[(method_name,budget,cal_cell)]
                    shrink=decision.shrink;upper=decision.selected_upper_mse_difference
                    cal_pairs=cc["source_pairs"] if cal_domain=="source" else cc["target_pairs_per_cell"]
                    fit_pairs=budget
                else:
                    kind,weights=fitted[(method_name,budget)];shrink=1.0;fit_pairs=budget
                stats=model.evaluate(bank,degraded,ns,kind,weights,shrink,divisor)
                if stats["anchor_max_change_kwh"]>1e-10:raise AssertionError("Anchor preservation failed")
                if stats["true_min_kwh"]<1-1e-10 or stats["true_max_kwh"]>9+1e-10:
                    raise AssertionError("Test controls are not robustly feasible")
                result.append({"seed":seed,"cell":cell,"fit_budget":budget,"method":method_name,
                    "basis":kind,"shrink_lambda":shrink,"fit_query_pairs":fit_pairs,
                    "calibration_domain":cal_domain,"calibration_pairs":cal_pairs,
                    "total_observed_pairs":fit_pairs+cal_pairs,"physical_rollouts":2*(fit_pairs+cal_pairs),
                    "calibration_upper_mse_difference":upper,**stats})
                if cell=="matched":
                    for name,wbank in model.witnesses(config).items():
                        pred=float((model.response_basis(wbank,ns,kind,divisor)@weights)[0]*shrink)
                        truth=float(ref.response_residual(wbank)[0])
                        witness_predictions.append({"seed":seed,"fit_budget":budget,"method":method_name,
                            "witness":name,"predicted_response_kwh":pred,"true_response_kwh":truth,
                            "absolute_error_kwh":abs(pred-truth)})
                    weight_rows.append({"seed":seed,"fit_budget":budget,"method":method_name,
                        "basis":kind,"shrink_lambda":shrink,"weights":weights.tolist()})
    return result,query_rows,cal_rows,witness_predictions,weight_rows


def witness_experiment(config):
    wc=config["witness"];_,_,_,_,ns=ref.anchor_system()
    sigma,alpha=wc["noise_std_kwh"],wc["two_sided_alpha"]
    z=float(norm.ppf(1-alpha/2));metadata=[];rows=[]
    for family_idx,(name,bank) in enumerate(model.witnesses(config).items()):
        effect=float(ref.response_residual(bank)[0])
        original_norm=float(np.linalg.norm(model.response_basis(bank,ns,"original")))
        area_difference=float(model.response_basis(bank,ns,"area_only")[0,0])
        entry={"witness":name,"original_response_feature_norm":original_norm,
            "area_feature_difference_scaled":area_difference,"true_alternative_effect_kwh":effect,
            "noiseless_original_representation_floor_kwh2":effect**2,
            "noise_std_kwh":sigma,
            "repetitions_for_95ci_halfwidth_below_effect":int(np.ceil((z*sigma/abs(effect))**2)),
            "repetitions_for_80pct_power":model.minimum_repetitions_for_power(effect,sigma,alpha,wc["target_power"]),
            "selection_used_simulator_effect":False,
            "analytic_power_uses_simulator_effect_for_evaluation":True,
            "control_u0_kw":bank.u0[0].tolist(),"control_u1_kw":bank.u1[0].tolist()}
        metadata.append(entry)
        for seed in config["seed_list"]:
            noise=rng(config,seed,100+family_idx).normal(0,sigma,max(wc["replication_counts"]))
            for truth_name,true_value in (("constant_efficiency_null",0.0),("soc_dependent_alternative",effect)):
                for count in wc["replication_counts"]:
                    observed_mean=float(true_value+noise[:count].mean())
                    half=z*sigma/np.sqrt(count)
                    rows.append({"seed":seed,"witness":name,"truth":truth_name,"replications":count,
                        "physical_rollouts":2*count,"observed_mean_kwh":observed_mean,
                        "ci_lower_kwh":observed_mean-half,"ci_upper_kwh":observed_mean+half,
                        "reject_zero":bool(abs(observed_mean)>half),
                        "analytic_power":model.known_sigma_power(true_value,sigma,count,alpha),
                        "true_effect_kwh":true_value})
    return rows,metadata


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=HERE/"results")
    args=parser.parse_args()
    config=json.loads((HERE/"protocol.json").read_text())
    lock=json.loads((HERE/"protocol.lock.json").read_text())
    if sha(HERE/"protocol.json")!=lock["protocol_sha256"]:
        raise RuntimeError("Protocol differs from pre-run lock")
    if sha(HERE/"original_reference.py")!=config["original_reference_sha256"]:
        raise RuntimeError("Original reference differs from archived source")
    for filename,digest in lock["implementation_sha256"].items():
        if sha(HERE/filename)!=digest:
            raise RuntimeError(f"Implementation differs from pre-run lock: {filename}")
    if args.output.exists():raise FileExistsError("Use a fresh output directory; existing results are never overwritten")
    args.output.mkdir(parents=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_invariants)
    buffer=io.StringIO()
    checks=unittest.TextTestRunner(stream=buffer,verbosity=2).run(suite)
    (args.output/"invariant_tests.txt").write_text(buffer.getvalue())
    if not checks.wasSuccessful():raise RuntimeError("Invariant tests failed before any main data")
    started=datetime.now(timezone.utc).isoformat();clock=time.perf_counter()
    all_rows=[];all_queries=[];all_cal=[];all_witness=[];all_weights=[]
    for seed in config["seed_list"]:
        rows,queries,cal,witness,weights=run_seed(config,seed)
        all_rows.extend(rows);all_queries.extend(queries);all_cal.extend(cal)
        all_witness.extend(witness);all_weights.extend(weights)
        print(f"seed {seed}: {len(rows)} held-out deployment evaluations completed",flush=True)
    frame=pd.DataFrame(all_rows);agg=aggregates(frame);pairs=paired(frame,config)
    wr,wmeta=witness_experiment(config);wframe=pd.DataFrame(wr)
    wag=[]
    for keys,g in wframe.groupby(["witness","truth","replications"]):
        wag.append(dict(zip(["witness","truth","replications"],keys))|
                   {"n_seeds":len(g),"observed_rejection_fraction":float(g.reject_zero.mean()),
                    "analytic_power":float(g.analytic_power.iloc[0]),
                    "true_effect_kwh":float(g.true_effect_kwh.iloc[0])})
    frames={"per_seed.csv":frame,"aggregate.csv":agg,"paired.csv":pairs,
            "query_ledger.csv":pd.DataFrame(all_queries),"calibration_ledger.csv":pd.DataFrame(all_cal),
            "witness_prediction_per_seed.csv":pd.DataFrame(all_witness),
            "witness_diagnostics_per_seed.csv":wframe,"witness_aggregate.csv":pd.DataFrame(wag)}
    for name,data in frames.items():data.to_csv(args.output/name,index=False)
    (args.output/"fitted_weights.json").write_text(json.dumps(clean(all_weights),indent=2))
    sa,ta,ua,pa,ns=ref.anchor_system()
    summary={"protocol_sha256":sha(HERE/"protocol.json"),"protocol_lock":lock,
        "started_utc":started,"finished_utc":datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds":time.perf_counter()-clock,
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
                       "scipy":scipy.__version__,"threadpools":threadpool_info()},
        "invariants":{"tests_run":checks.testsRun,"passed":checks.wasSuccessful(),
            "anchor_rank":int(np.linalg.matrix_rank(pa)),"original_null_dimension":ns.shape[1],
            "original_paired_rank_upper_bound":int(np.linalg.matrix_rank(ns[3:])),
            "area_null_dimension":ns.shape[1]+1,
            "anchor_baseline_terminal_kwh":ref.baseline(sa,ua)[:,-1].tolist(),
            "anchor_baseline_operating_violations":int((ref.baseline(sa,ua)>9).sum()),
            "max_observed_anchor_change_kwh":float(frame.anchor_max_change_kwh.max())},
        "witness_metadata":wmeta,"per_seed_rows":len(frame),"query_rows":len(all_queries),
        "calibration_rows":len(all_cal),"experiment_driven_protocol_changes":[],
        "invalidated_runs":[],"novelty_status":"Candidate combination; no claim of first use or established novelty",
        "primary_budget":config["experiment"]["primary_budget"],
        "primary_results":agg[(agg.fit_budget==config["experiment"]["primary_budget"]) &
            agg.metric.isin(["response_mae_kwh","response_mse_kwh2","shrink_lambda"])].to_dict("records"),
        "limitations":["Synthetic battery, same mechanism family in training and evaluation",
            "Target calibration uses 128 additional label pairs per deployment cell",
            "MSE calibration guard is an approximate Student-t heuristic, not a formal safety or MAE guarantee",
            "Area feature repairs one structural blind spot; general OOD adaptation is not established",
            "Original anchors include operating-band violations; preserved for exact comparability",
            "Raw outputs are not constrained by a physical optimization layer",
            "Witness diagnostics are separate from fitting and do not constitute adaptive feature expansion",
            "Descriptive seed intervals and multiple comparisons are not confirmatory novelty evidence"]}
    (args.output/"results.json").write_text(json.dumps(clean(summary),ensure_ascii=False,indent=2))
    hashes={path.name:sha(path) for path in sorted(args.output.iterdir()) if path.is_file()}
    (args.output/"artifact_hashes.json").write_text(json.dumps(hashes,indent=2))
    print(json.dumps({"completed":True,"protocol_sha256":summary["protocol_sha256"],
        "rows":len(frame),"tests":checks.testsRun,"seconds":summary["elapsed_seconds"]}),flush=True)


if __name__=="__main__":main()
