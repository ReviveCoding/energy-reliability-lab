"""Independent statistics and accounting from saved artifacts only.

This program does not import the experiment runner, model or audit modules.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp, binomtest, beta

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/v15/physical"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def holm(values):
    values = np.asarray(values, float)
    order = np.argsort(values)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(values[order] * (len(order) - np.arange(len(order)))))
    return adjusted


def paired(a, b, margin, family_size):
    difference = np.asarray(a) - np.asarray(b)
    n = len(difference)
    mean, se = float(difference.mean()), float(difference.std(ddof=1) / np.sqrt(n))
    p = float(ttest_1samp(difference, 0).pvalue) if se > 0 else (1. if mean == 0 else 0.)
    half = float(t.ppf(.975, n-1) * se)
    wins, losses = int((difference < -1e-12).sum()), int((difference > 1e-12).sum())
    practical = np.asarray(a) - (1-margin) * np.asarray(b)
    upper = float(practical.mean() + t.ppf(1-.05/family_size, n-1) * practical.std(ddof=1) / np.sqrt(n))
    return dict(n=n, candidate_mean=float(np.mean(a)), reference_mean=float(np.mean(b)),
                difference=mean, relative_change_percent=100*mean/float(np.mean(b)),
                ci95_low=mean-half, ci95_high=mean+half, p_t=p,
                p_sign=float(binomtest(wins, wins+losses, .5).pvalue) if wins+losses else 1.,
                wins=wins, ties=n-wins-losses, losses=losses, practical_margin=margin,
                practical_simultaneous95_high=upper)


def calibration_audit(cfg):
    directory = OUT / "calibration"
    if not (directory / "RUN.json").exists():
        return dict(status="not_run", passed=False)
    summary = pd.read_csv(directory / "summary.csv")
    samples = np.load(directory / "trials.npz")
    required = summary[(summary.method != "v12_gray7") & summary.geometry.isin(["near_zero", "adversarial"]) &
                       (((summary.contract == "iid") & summary.noise_mode.isin(cfg["primary_contracts"]["iid"])) |
                        ((summary.contract == "corr") & (summary.noise_mode == "gaussian_correlated")))]
    comparisons = []
    for row in summary.itertuples(index=False):
        key = "__".join([row.noise_mode, row.contract, row.method, row.geometry])
        h = samples[key + "__harmful"]
        d = samples[key + "__delta"]
        f = samples[key + "__event_failure"]
        assert len(h) == cfg["calibration_trials"]
        assert int(h.sum()) == row.harmful_adoptions and int(f.sum()) == row.event_failures
        np.testing.assert_allclose(float(d.mean()), row.mean_menu_mse_difference, atol=1e-14)
    for row in required.itertuples(index=False):
        key = "__".join([row.noise_mode, row.contract, row.method, row.geometry])
        reference = "__".join([row.noise_mode, row.contract, "v12_gray7", row.geometry])
        a = samples[key + "__harmful"].astype(int)
        b = samples[reference + "__harmful"].astype(int)
        positive = int(((a == 1) & (b == 0)).sum())
        negative = int(((a == 0) & (b == 1)).sum())
        # Excess harm <= positive-discordance probability. This exact upper
        # bound deliberately ignores negative discordances, so it is conservative.
        alpha = .05 / max(len(required), 1)
        upper = 1. if positive == len(a) else float(beta.ppf(1-alpha, positive+1, len(a)-positive))
        comparisons.append(dict(contract=row.contract, noise_mode=row.noise_mode, method=row.method,
                                geometry=row.geometry, n=len(a), positive_discordances=positive,
                                negative_discordances=negative, paired_excess_rate=float((a-b).mean()),
                                exact_family95_excess_upper=upper,
                                tolerance=cfg["harmful_adoption_excess_tolerance"],
                                passed=upper <= cfg["harmful_adoption_excess_tolerance"]))
    assert len(comparisons) == 30
    destination = directory / "independent_harm_comparisons.csv"
    expected_csv = pd.DataFrame(comparisons).to_csv(index=False)
    if destination.exists():
        assert destination.read_text() == expected_csv, "Calibration verification changed"
    else:
        destination.write_text(expected_csv)
    return dict(status="complete", passed=bool(comparisons and all(x["passed"] for x in comparisons)),
                independent_trials_per_noise=cfg["calibration_trials"], required_comparisons=len(comparisons),
                maximum_family_upper=max([x["exact_family95_excess_upper"] for x in comparisons], default=None),
                scope="fixed geometric templates; no continuous-domain or hardware certificate")


def baseline_inventory(cfg, phase, rows):
    common = {"family_audit", "v12_gray7", "v12_weighted", "frozen_base", "target36_unchecked",
              "target72_unchecked", "target108_unchecked", "target144_unchecked",
              "v14_cellwise_observed", "v14_stability", "v14_hierarchical", "v14_safe",
              "safe_depth1", "safe_depth2", "point_depth2"} | {"path_w%03d" % round(w*100) for w in cfg["weights"]}
    expected = {"iid": common | {"legacy_joint"},
                "corr": common | {"legacy_block3", "target108_block3", "target72_block3"}}
    inventory, comparisons = {}, []
    for contract, names in expected.items():
        group = rows[rows.contract == contract]
        assert set(group.method) == names
        for _, cell in group.groupby(["seed", "noise_mode", "method"]): assert len(cell) == 12
        inventory[contract] = sorted(names)
        pivot = group[group.noise_mode.isin(cfg["primary_contracts"][contract])].groupby(["seed", "method"]).response_mae_kwh.mean().unstack()
        for method in sorted(names - {"v12_gray7"}):
            comparisons.append(dict(contract=contract, candidate=method, reference="v12_gray7", phase=phase,
                                    status="diagnostic_unadjusted", **paired(pivot[method], pivot.v12_gray7, .01, 2)))
    pd.DataFrame(comparisons).to_csv(OUT / phase / "baseline_comparisons.csv", index=False)
    return dict(passed=True, methods_by_contract=inventory, total_performance_rows=len(rows),
                exact_v13_replay=False, frozen_v14_registry_retained=True)


def teacher_audit(cfg):
    table = pd.read_csv(OUT / "training/teacher_losses.csv")
    assert len(table) == 12*12*2 and set(table.seed) == set(cfg["development_seeds"])
    assert not table.duplicated(["seed","contract","mechanism","cell"]).any()
    checked = 0
    for seed, rows in table.groupby("seed"):
        with np.load(OUT / "training" / ("seed_%d.npz" % seed)) as data:
            for row in rows.itertuples():
                a,b,ref,y = [data[row.key+"_"+name] for name in ("gray4","gray7","reference","truth")]
                strengths = data[row.key+"_lambdas"]
                assert a.shape == b.shape == ref.shape == y.shape == (1024,)
                assert strengths.shape == (5,8*len(cfg["primary_contracts"][row.contract]))
                assert np.isfinite(strengths).all() and (strengths>=0).all() and (strengths<=1).all()
                values=[]
                for k,w in enumerate(cfg["weights"]):
                    prediction=ref[None,:]+strengths[k,:,None]*((1-w)*a+w*b-ref)[None,:]
                    values.append(float(np.abs(prediction-y[None,:]).mean()))
                np.testing.assert_allclose(values,json.loads(row.losses_json),rtol=0,atol=2e-14)
                np.testing.assert_allclose(values,data[row.key+"_losses"],rtol=0,atol=2e-14)
                checked += 5
    start=json.loads((OUT/"training/RUN_START.json").read_text())
    end=json.loads((OUT/"training/RUN.json").read_text())
    assert start["source_sha256"] == end["source_sha256"]
    for name in ("methods.py","run.py","protocol.json"):
        key="v15/physical/"+name
        assert sha(ROOT/key)==end["source_sha256"][key], "Runtime scientific source changed since training"
    selection=json.loads((OUT/"selected_parameters.json").read_text())
    assert not selection["trees_refitted_on_selection"] and not selection["final_results_seen"]
    assert selection["trained_registry_sha256"]==sha(OUT/"trained_registry.json")
    assert selection["selection_results_sha256"]==sha(OUT/"selection/per_seed.csv")
    data=pd.read_csv(OUT/"selection/per_seed.csv")
    choices=[]
    for variant in cfg["selectable_variants"]:
        changes=[]
        for contract,modes in cfg["primary_contracts"].items():
            means=data[(data.contract==contract)&data.noise_mode.isin(modes)].groupby(["seed","method"]).response_mae_kwh.mean().unstack()
            changes.append(float(means[variant].mean()/means.v12_gray7.mean()-1))
        choices.append((round(max(changes),12),cfg["selectable_variants"].index(variant),variant))
    assert selection["selected_variant"]==min(choices)[2]
    return dict(passed=True,teacher_records=len(table),post_audit_losses_recomputed=checked,
                selection_rule_recomputed=True,offline_only=True,final_teacher_records=0)


def independent_constraints(box):
    rows,lo,hi=[],[],[]
    ts=((box["temperature_min"]-20)/10,(box["temperature_max"]-20)/10)
    ss=(box["soc_min"]-.5,box["soc_max"]-.5)
    for temp,s,exposure in itertools.product(ts,ss,(0.,box["cumulative_discharge_max"])):
        rows.append([0,temp,0,-exposure/10,s,0,exposure/10]);lo.append(.8-.93);hi.append(.98-.93)
    for temp,s,exposure in itertools.product(ts,ss,(0.,box["cumulative_charge_max"])):
        rows.append([-1,0,-temp,-exposure/10,0,-s,-exposure/10]);lo.append(1/.98-1/.94);hi.append(1/.8-1/.94)
    return np.array(rows),np.array(lo),np.array(hi)


def tree_leaf(tree,x):
    while tree["kind"]=="split":tree=tree["left"] if x[tree["feature"]]<=tree["threshold"] else tree["right"]
    return tree


def independently_routed_weight(model,x):
    if x.shape!=(3,) or not np.isfinite(x).all():return 1.
    z=(x-np.array(model["feature_center"]))/np.array(model["feature_scale"])
    distance=np.sqrt(((np.array(model["support_features"])-z)**2).sum(axis=1)).min()
    if distance>model["settings"]["support_radius"]:return 1.
    weight=tree_leaf(model["tree"],x)["weight"]
    folded=[tree_leaf(tree,x)["weight"] for tree in model["leave_one_seed_trees"].values()]
    if model["guarded"] and weight<1:
        votes=sum(w<1. for w in folded)
        if votes<np.ceil(.75*len(folded)) or np.ptp([weight]+folded)>.25:return 1.
    return weight


def original_metrics(cfg,phase):
    """Recompute native losses, constraints and deployments from saved arrays."""
    directory=OUT/phase
    rows=pd.read_csv(directory/"per_seed.csv")
    certificates=pd.read_csv(directory/"certificates.csv")
    routes=pd.read_csv(directory/"model_routes.csv")
    registry=json.loads((OUT/"trained_registry.json").read_text())
    a,lo,hi=independent_constraints(cfg["gray_box"])
    counted=0;route_count=0
    for seed,seed_rows in rows.groupby("seed"):
        lock=json.loads((directory/"model_locks"/("seed_%d.json"%seed)).read_text())
        locked={(m["mechanism"],m["cell"],m["contract"],m["method"]):np.array(m["coefficients"]) for m in lock["models"]}
        cs=certificates[certificates.seed==seed].set_index(["mechanism","cell","contract","method","noise_mode"])
        with np.load(directory/"evaluation_arrays"/("seed_%d.npz"%seed)) as data:
            np.testing.assert_array_equal(data["constraint_A"],a)
            np.testing.assert_array_equal(data["constraint_low"],lo)
            np.testing.assert_array_equal(data["constraint_high"],hi)
            for (mechanism,cell),group in seed_rows.groupby(["mechanism","cell"]):
                key=str(list(cfg["mechanisms"]).index(mechanism))+"_"+str(cfg["cells"].index(cell))
                features,response=data[key+"_features"],data[key+"_response"]
                menu,truth=data[key+"_menu_features"],data[key+"_menu_truth"]
                coefs=np.stack([json.loads(s) for s in group.coefficients_json])
                predicted=features@coefs.T
                np.testing.assert_allclose(np.abs(predicted-response[:,None]).mean(axis=0),group.response_mae_kwh,rtol=1e-11,atol=2e-14)
                np.testing.assert_allclose(((predicted-response[:,None])**2).mean(axis=0),group.response_mse_kwh2,rtol=1e-11,atol=2e-14)
                slack=np.minimum(a@coefs.T-lo[:,None],hi[:,None]-a@coefs.T).min(axis=0)
                np.testing.assert_allclose(slack,group.constraint_min_slack,rtol=0,atol=2e-14)
                assert slack.min()>=-1e-8 and group.anchor_max_change_kwh.eq(0).all()
                for row,coef in zip(group.itertuples(),coefs):
                    models=locked[(mechanism,cell,row.contract,row.method)]
                    frozen=locked[(mechanism,cell,row.contract,"frozen_base")][0]
                    if row.certificate_algorithm=="none":expected=models[0]
                    else:
                        certificate=cs.loc[(mechanism,cell,row.contract,row.method,row.noise_mode)]
                        lam=float(certificate.deployed_lambda)
                        expected=(1-lam)*frozen+lam*models[int(certificate.selected_index)]
                        mse=float(np.mean((menu@coef-truth)**2))
                        base_mse=float(np.mean((menu@frozen-truth)**2))
                        np.testing.assert_allclose([mse,base_mse],[certificate.menu_deployed_mse,certificate.menu_reference_mse],rtol=1e-10,atol=2e-14)
                        assert bool(certificate.harmful_adoption)==bool(certificate.accepted and mse>base_mse+1e-12)
                    np.testing.assert_allclose(coef,expected,rtol=0,atol=2e-14)
                    counted+=1
                rr=routes[(routes.seed==seed)&(routes.mechanism==mechanism)&(routes.cell==cell)]
                for row in rr.itertuples():
                    x=np.array(json.loads(row.feature_json))
                    fit=locked[(mechanism,cell,row.contract,"v12_gray7")][0]
                    np.testing.assert_allclose(x,[float(data[key+"_fit_mean_temperature"]),fit[0],fit[3]],rtol=0,atol=2e-14)
                    if row.method in ("safe_depth1","safe_depth2","point_depth2"):
                        expected=independently_routed_weight(registry["contracts"][row.contract][row.method],x)
                        assert row.weight==expected
                        route_count+=1
    assert counted==len(rows)
    # Endpoint action really is the original singleton, including its audit.
    pivot=rows.pivot(index=["seed","mechanism","cell","contract","noise_mode"],columns="method",values="response_mae_kwh")
    np.testing.assert_array_equal(pivot.path_w100,pivot.v12_gray7)
    return dict(passed=True,rows_recomputed=counted,observable_routes_recomputed=route_count,
                fixed_gray7_endpoint_exact=True,coefficient_constraints_recomputed=True,
                imports_runtime_or_model=False)


def audit_phase(cfg, phase):
    directory = OUT / phase
    rows = pd.read_csv(directory / "per_seed.csv")
    certificates = pd.read_csv(directory / "certificates.csv")
    plans = pd.read_csv(directory / "audit_plans.csv")
    purchases = pd.read_csv(directory / "policy_footprints.csv.gz")
    queries = pd.read_csv(directory / "query_ledger.csv.gz")
    routes = pd.read_csv(directory / "model_routes.csv")
    expected = set(cfg[phase + "_seeds"])
    grain = ["seed", "mechanism", "cell", "contract", "noise_mode", "method"]
    assert set(rows.seed) == expected and not rows.duplicated(grain).any()
    assert rows.n_observed_pairs.max() == 144
    assert rows.anchor_max_change_kwh.max() == 0
    assert rows.constraint_min_slack.min() >= -1e-8 and rows.constrained.all()
    assert set(rows.mechanism) == set(cfg["mechanisms"])
    assert set(rows.cell) == set(cfg["cells"]) and set(rows.noise_mode) == set(cfg["noise_modes"])
    for _, group in rows.groupby(["seed", "contract", "noise_mode", "method"]):
        assert len(group) == 12
    pgrain = ["seed", "mechanism", "cell", "contract", "method"]
    assert not purchases.duplicated(pgrain + ["role", "point_index", "replication"]).any()
    actual = purchases.groupby(pgrain).size().sort_index()
    advertised = rows.drop_duplicates(pgrain).set_index(pgrain).n_observed_pairs
    pd.testing.assert_series_equal(actual, advertised[advertised > 0].sort_index(), check_names=False)
    for row in plans.itertuples(index=False):
        counts = np.array(json.loads(row.counts_json))
        assert counts.sum() == row.n_target_audit_pairs
        assert row.planned_before_audit and row.path_frozen_before_audit
        if row.certificate_algorithm == "block_t":
            assert len(set(counts)) == 1 and row.df == counts[0]-1
        else:
            assert row.df == counts.sum()-12 and counts.min() >= 2
        if row.method == "v12_gray7" or row.method.startswith(("v14_", "path_w", "safe_", "point_")):
            np.testing.assert_allclose(row.critical, t.ppf(.975, row.df), atol=1e-14)
    assert not certificates.loc[certificates.event_contains_truth, "harmful_adoption"].any()
    assert not certificates.population_mae_certificate.any()
    assert not queries.duplicated(["seed", "mechanism", "cell", "noise_mode", "role", "point_index", "replication"]).any()
    # Verify every audit purchase is backed by a saved shared measurement.
    query_keys = set(map(tuple, queries[["seed", "mechanism", "cell", "noise_mode", "role", "point_index", "replication"]].to_numpy()))
    for p in purchases.itertuples(index=False):
        for noise in (cfg["noise_modes"] if p.role == "audit" else ["shared_fit"]):
            assert (p.seed, p.mechanism, p.cell, noise, p.role, p.point_index, p.replication) in query_keys
    registry_hash = hashlib.sha256(json.dumps(json.loads((OUT / "trained_registry.json").read_text()),
                                             sort_keys=True, allow_nan=False).encode()).hexdigest()
    for seed in expected:
        lock = json.loads((directory / "model_locks" / ("seed_%d.json" % seed)).read_text())
        assert not lock["audit_observations_seen"] and lock["registry_sha256"] == registry_hash
    selected = json.loads((OUT / "selected_parameters.json").read_text())["selected_variant"]
    primary, secondary, contrasts = [], [], []
    for contract, modes in cfg["primary_contracts"].items():
        pivot = rows[(rows.contract == contract) & rows.noise_mode.isin(modes)].groupby(["seed", "method"]).response_mae_kwh.mean().unstack()
        for candidate in [selected] + [m for m in ("safe_depth1","safe_depth2","point_depth2","v14_safe","family_audit","target72_unchecked","target108_unchecked","target144_unchecked") if m != selected]:
            values = paired(pivot[candidate].to_numpy(), pivot.v12_gray7.to_numpy(), .01, 2)
            record = dict(contract=contract, candidate=candidate, reference="v12_gray7", phase=phase,
                          family="physical_v15_two_contracts" if candidate == selected else "diagnostic_unadjusted", **values)
            (primary if candidate == selected else secondary).append(record)
            if candidate == selected:
                contrasts.extend(dict(seed=int(seed), contract=contract, candidate=float(pivot.loc[seed, candidate]),
                                      reference=float(pivot.loc[seed, "v12_gray7"]),
                                      difference=float(pivot.loc[seed, candidate]-pivot.loc[seed, "v12_gray7"])) for seed in pivot.index)
    for key in ("p_t", "p_sign"):
        for row, adjusted in zip(primary, holm([x[key] for x in primary])):
            row[key + "_holm"] = float(adjusted)
    for row in primary:
        row["performance_gate_passed"] = bool(row["relative_change_percent"] <= -1 and
                                               row["practical_simultaneous95_high"] < 0 and row["p_t_holm"] < .05)
    pd.DataFrame(primary).to_csv(directory / "primary_comparisons.csv", index=False)
    pd.DataFrame(secondary).to_csv(directory / "secondary_comparisons.csv", index=False)
    pd.DataFrame(contrasts).to_csv(directory / "primary_per_seed.csv", index=False)
    pivot = rows.pivot(index=["seed", "mechanism", "cell", "contract", "noise_mode"], columns="method", values="response_mae_kwh")
    harm = {m: int(((pivot[m]-pivot.frozen_base)>1e-12).sum()) for m in ("v12_gray7", "v14_safe", selected)}
    inventory = baseline_inventory(cfg, phase, rows)
    selected_routes = routes[routes.method == selected]
    route_reasons = selected_routes.route_json.map(lambda value: json.loads(value)["reason"])
    return dict(passed=True, seeds=len(expected), performance_rows=len(rows), primary=primary,
                complete_baseline_inventory=inventory,
                exact_cost_and_unique_ledger=True, no_covered_event_harm=True, constraints_and_anchors=True,
                pre_audit_locks=True, gray7_endpoint_rate=float(selected_routes.fallback.mean()),
                support_fallback_rate=float(route_reasons.isin(["invalid_features", "outside_development_support"]).mean()),
                route_reason_counts={str(k): int(v) for k, v in route_reasons.value_counts().items()},
                continuous_MAE_harm_vs_frozen=harm,
                certificate_harm_count=int(certificates.harmful_adoption.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["development", "selection", "final"], required=True)
    args = parser.parse_args()
    cfg = json.loads((HERE / "protocol.json").read_text())
    result = audit_phase(cfg, args.phase)
    calibration = calibration_audit(cfg)
    before = json.loads((OUT / "prior_preservation_before.json").read_text())
    for name, digest in before.items():
        assert sha(ROOT / name) == digest
    result["immutable_prior_files_unchanged"] = len(before)
    result["historical_files_unchanged"] = len(json.loads((ROOT / "config/frozen_files.json").read_text()))
    result["selected_variant"] = json.loads((OUT / "selected_parameters.json").read_text())["selected_variant"]
    result["teacher_evidence"] = teacher_audit(cfg)
    result["original_metrics_recomputed"] = original_metrics(cfg, args.phase)
    if args.phase == "final":
        lock = json.loads((OUT / "protocol_lock.json").read_text())
        for key in ("files", "prefinal_artifacts"):
            for name, digest in lock[key].items(): assert sha(ROOT / name) == digest
        start = json.loads((OUT / "final_run_started.json").read_text())
        assert start["protocol_lock_sha256"] == sha(OUT / "protocol_lock.json")
        assert start["final_evaluation_attempt"] == 1 and start["seeds"] == cfg["final_seeds"]
    result["calibration"] = calibration
    result["historical_v13_exact_comparator"] = "NOT_VERIFIED_PENDING_ORIGINAL_SOURCE"
    result["promotion"] = {r["contract"]: (bool(r["performance_gate_passed"] and calibration["passed"])
                                        if args.phase == "final" else False) for r in result["primary"]}
    result["contract_decisions"] = {contract: ("promote_selected_within_this_contract" if passed else "retain_v12_gray7")
                                    for contract, passed in result["promotion"].items()}
    result["promotion_all_contracts"] = bool(result["promotion"] and all(result["promotion"].values()))
    result["decision"] = ("promote_selected_in_both_registered_contracts" if result["promotion_all_contracts"]
                          else "retain_v12_gray7_globally")
    result["promotion_scope"] = "conditional_simulator_contract_only" if args.phase == "final" else "development_only"
    write(OUT / args.phase / "INDEPENDENT_VERIFICATION.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
