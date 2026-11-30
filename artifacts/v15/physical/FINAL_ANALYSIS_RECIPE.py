"""Post-final descriptive summaries from saved rows; no experiment imports.

This script writes only new derived v15 Physical reports. Run in a reproduction
copy after delivery. It does not modify the protocol, source or existing raw data.
Cell/noise and historical-method comparisons are explicitly post-hoc diagnostics.
"""
from pathlib import Path
import hashlib
import json
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
cfg = json.loads((ROOT / "v15/physical/protocol.json").read_text())
selected = json.loads((OUT / "selected_parameters.json").read_text())["selected_variant"]
verification = json.loads((OUT / "final/INDEPENDENT_VERIFICATION.json").read_text())
run = json.loads((OUT / "final/RUN.json").read_text())
assert verification["passed"] and run["seeds"] == cfg["final_seeds"]

def stats(frame, methods, grouping):
    """Average internal cells first; every row reports the actual seed count."""
    seed_means = frame.groupby(["seed"] + grouping + ["method"]).response_mae_kwh.mean().unstack("method")
    records = []
    groups = seed_means.groupby(level=grouping) if grouping else [((), seed_means)]
    for key, group in groups:
        key = key if isinstance(key, tuple) else (key,)
        base = group["v12_gray7"]
        for method in methods:
            candidate = group[method]
            difference = candidate - base
            records.append(dict(zip(grouping, key), candidate=method, reference="v12_gray7",
                n=len(group), candidate_mean=float(candidate.mean()), reference_mean=float(base.mean()),
                difference=float(difference.mean()), relative_change_percent=float(100*difference.mean()/base.mean()),
                wins=int((difference < -1e-12).sum()), losses=int((difference > 1e-12).sum()),
                ties=int((difference.abs() <= 1e-12).sum()), status="posthoc_descriptive_not_promotion"))
    return records

phases = {}
for phase in ("development", "selection", "final"):
    rows = pd.read_csv(OUT / phase / "per_seed.csv")
    means = []
    for contract, modes in cfg["primary_contracts"].items():
        sub = rows[(rows.contract == contract) & rows.noise_mode.isin(modes)]
        means += stats(sub, sorted(sub.method.unique()), ["contract"])
    phases[phase] = means
    pd.DataFrame(means).to_csv(OUT / (phase + "_descriptive_method_comparisons.csv"), index=False)

rows = pd.read_csv(OUT / "final/per_seed.csv")
methods = [selected, "v14_safe", "point_depth2", "target144_unchecked", "frozen_base"]
noise = stats(rows, methods, ["contract", "noise_mode"])
cells = []
for contract, modes in cfg["primary_contracts"].items():
    sub = rows[(rows.contract == contract) & rows.noise_mode.isin(modes)]
    cells += stats(sub, methods, ["contract", "mechanism", "cell"])
pd.DataFrame(noise).to_csv(OUT / "final_posthoc_noise_breakdown.csv", index=False)
pd.DataFrame(cells).to_csv(OUT / "final_posthoc_cell_breakdown.csv", index=False)

certificates = pd.read_csv(OUT / "final/certificates.csv")
harm = certificates[certificates.harmful_adoption].copy()
harm.to_csv(OUT / "final_harm_records.csv", index=False)
harm_summary = []
for (contract, mode, method), group in certificates.groupby(["contract", "noise_mode", "method"]):
    harm_summary.append(dict(contract=contract, noise_mode=mode, method=method, records=len(group),
        harmful_records=int(group.harmful_adoption.sum()),
        harmful_records_with_valid_assumptions=int((group.harmful_adoption & group.assumptions_satisfied).sum()),
        covered_event_harm=int((group.harmful_adoption & group.event_contains_truth).sum()),
        accepted_records=int(group.accepted.sum()),
        status="shared_seed_cell_noise_records_not_independent_trials"))
pd.DataFrame(harm_summary).to_csv(OUT / "final_harm_summary.csv", index=False)

route = pd.read_csv(OUT / "final/model_routes.csv")
route = route[route.method == selected]
reasons = route.route_json.map(lambda x: json.loads(x)["reason"])
summary = dict(project="physical", version=15, selected_variant=selected,
    learned_deployable_policy="exact Gray7 root leaf under both registered contracts",
    independent_validity_passed=verification["passed"],
    primary=verification["primary"], promotion=verification["promotion"],
    promotion_all_contracts=verification["promotion_all_contracts"], decision=verification["decision"],
    selected_is_bit_exact_gray7=all(r["difference"] == 0 for r in verification["primary"]),
    seed_scope=dict(development=12, selection=12, final=24, independent_unit="seed after internal averaging",
                    new_final_seeds=cfg["final_seeds"], observed_sites=0),
    performance_rows=len(rows), route_count=len(route),
    route_reason_counts={str(k): int(v) for k, v in reasons.value_counts().items()},
    gray7_endpoint_rate=float((route.weight == 1).mean()),
    original_metrics_recomputed=verification["original_metrics_recomputed"],
    calibration=verification["calibration"], teacher_evidence=verification["teacher_evidence"],
    final_seconds=run["seconds"], environment=run["runtime"],
    exact_deployment_pair_budget=144, physical_rollouts_per_policy=288,
    immutable_prior_files_unchanged=verification["immutable_prior_files_unchanged"],
    historical_baseline_files_unchanged=verification["historical_files_unchanged"],
    source_commit="ba957cdc506511e138b16ae0654f327d4a066d99",
    protocol_lock_sha256=hashlib.sha256((OUT / "protocol_lock.json").read_bytes()).hexdigest(),
    final_attempt=json.loads((OUT / "final_run_started.json").read_text())["final_evaluation_attempt"],
    harm_records=len(harm),
    harm_unique_seed_cells=int(harm[["seed", "mechanism", "cell", "noise_mode"]].drop_duplicates().shape[0]),
    harm_records_with_valid_assumptions=int(harm.assumptions_satisfied.sum()),
    selected_harm_records=int((harm.method == selected).sum()),
    selected_harm_records_with_valid_assumptions=int(((harm.method == selected) & harm.assumptions_satisfied).sum()),
    covered_event_harm=int((harm.harmful_adoption & harm.event_contains_truth).sum()),
    descriptive_method_comparisons=phases,
    descriptive_breakdown_status="posthoc diagnostics, not additional promotion families or causal evidence",
    failed_performance_gates={r["contract"]: [name for name, ok in {
        "mean_MAE_improvement_at_least_1_percent": r["relative_change_percent"] <= -1,
        "simultaneous_practical_upper_below_zero": r["practical_simultaneous95_high"] < 0,
        "Holm_t_p_below_0.05": r["p_t_holm"] < .05}.items() if not ok] for r in verification["primary"]},
    limitations=["Synthetic model; 24 seeds are not 24 battery sites or devices",
        "Gaussian audit certificate is conditional fixed-menu MSE, not continuous test MAE",
        "Finite harmful geometry calibration only; no universal harm or hardware claim",
        "Offline simulator truth used for development teacher losses; separately disclosed",
        "No exact original v13 cellwise comparator source",
        "Native Windows scientific evaluation not performed"])
(OUT / "FINAL_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
print(json.dumps({k: summary[k] for k in ("independent_validity_passed", "decision", "primary", "final_seconds", "harm_records", "selected_harm_records")}, indent=2))
