"""Independent statistics and accounting from saved artifacts only.

This program does not import the experiment runner, model or audit modules.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp, binomtest, beta

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "artifacts/v14/physical"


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
    pd.DataFrame(comparisons).to_csv(directory / "independent_harm_comparisons.csv", index=False)
    return dict(status="complete", passed=bool(comparisons and all(x["passed"] for x in comparisons)),
                independent_trials_per_noise=cfg["calibration_trials"], required_comparisons=len(comparisons),
                maximum_family_upper=max([x["exact_family95_excess_upper"] for x in comparisons], default=None),
                scope="fixed geometric templates; no continuous-domain or hardware certificate")


def baseline_inventory(cfg, phase, primary_rows):
    """Retain every executable v12 arm without adding a statistical sample."""
    supplement = OUT / (phase + "_baseline_supplement")
    combined = primary_rows.copy()
    supplemental_rows = 0
    if (supplement / "RUN.json").exists():
        receipt = json.loads((supplement / "RUN.json").read_text())
        assert receipt["diagnostic_baseline_supplement"] and receipt["additional_independent_seeds"] == 0
        extra = pd.read_csv(supplement / "per_seed.csv")
        assert set(extra.seed) == set(cfg[phase + "_seeds"])
        assert extra.anchor_max_change_kwh.max() == 0 and extra.constraint_min_slack.min() >= -1e-8
        assert extra.constrained.all()
        grain = ["seed", "mechanism", "cell", "contract", "method"]
        purchases = pd.read_csv(supplement / "policy_footprints.csv.gz")
        queries = pd.read_csv(supplement / "query_ledger.csv.gz")
        assert not purchases.duplicated(grain + ["role", "point_index", "replication"]).any()
        counts = purchases.groupby(grain).size().sort_index()
        expected = extra.drop_duplicates(grain).set_index(grain).n_observed_pairs.sort_index()
        pd.testing.assert_series_equal(counts, expected, check_names=False)
        qgrain = ["seed", "mechanism", "cell", "noise_mode", "role", "point_index", "replication"]
        assert not queries.duplicated(qgrain).any()
        observed = set(map(tuple, queries[qgrain].to_numpy()))
        for p in purchases.itertuples(index=False):
            for mode in (cfg["noise_modes"] if p.role == "audit" else ["shared_fit"]):
                assert (p.seed, p.mechanism, p.cell, mode, p.role, p.point_index, p.replication) in observed
        plans = pd.read_csv(supplement / "audit_plans.csv")
        assert plans.planned_before_audit.all() and plans.path_frozen_before_audit.all()
        certificates = pd.read_csv(supplement / "certificates.csv")
        assert not certificates.loc[certificates.event_contains_truth, "harmful_adoption"].any()
        for p in plans.itertuples(index=False):
            allocation = np.array(json.loads(p.counts_json))
            assert allocation.sum() == p.n_target_audit_pairs
            assert p.df == (allocation[0]-1 if p.certificate_algorithm == "block_t" else allocation.sum()-12)
            if p.method == "v12_weighted":
                np.testing.assert_allclose(json.loads(p.critical_json), t.ppf(1-.025*np.array([.1,.7,.1,.1]), p.df), atol=1e-14)
        for name, digest in receipt["artifacts"].items():
            assert sha(ROOT / name) == digest
        supplemental_rows = len(extra)
        combined = pd.concat([combined, extra], ignore_index=True)
    grain = ["seed", "mechanism", "cell", "contract", "noise_mode", "method"]
    assert not combined.duplicated(grain).any()
    common = {"family_audit", "v12_gray7", "v12_weighted", "cellwise_observed", "stability",
              "hierarchical", "safe", "frozen_base", "target36_unchecked", "target72_unchecked",
              "target108_unchecked", "target144_unchecked"}
    expected = {"iid": common | {"legacy_joint"},
                "corr": common | {"legacy_block3", "target108_block3", "target72_block3"}}
    inventory, comparisons = {}, []
    for contract, names in expected.items():
        group = combined[combined.contract == contract]
        assert set(group.method) == names
        for _, cell in group.groupby(["seed", "noise_mode", "method"]):
            assert len(cell) == 12
        inventory[contract] = sorted(names)
        pivot = group[group.noise_mode.isin(cfg["primary_contracts"][contract])].groupby(["seed", "method"]).response_mae_kwh.mean().unstack()
        for method in sorted(names - {"v12_gray7", "safe", "hierarchical", "stability", "cellwise_observed"}):
            comparisons.append(dict(contract=contract, candidate=method, reference="v12_gray7", phase=phase,
                                    status="diagnostic_unadjusted", **paired(pivot[method], pivot.v12_gray7, .01, 2)))
    pd.DataFrame(comparisons).to_csv(OUT / phase / "baseline_comparisons.csv", index=False)
    return dict(passed=True, methods_by_contract=inventory, supplement_rows=supplemental_rows,
                total_performance_rows=len(combined), supplement_additional_independent_seeds=0)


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
        if row.method in ("v12_gray7", "cellwise_observed", "stability", "hierarchical", "safe"):
            np.testing.assert_allclose(row.critical, t.ppf(.975, row.df), atol=1e-14)
    assert not certificates.loc[certificates.event_contains_truth, "harmful_adoption"].any()
    assert not certificates.population_mae_certificate.any()
    assert not queries.duplicated(["seed", "mechanism", "cell", "noise_mode", "role", "point_index", "replication"]).any()
    # Verify every audit purchase is backed by a saved shared measurement.
    query_keys = set(map(tuple, queries[["seed", "mechanism", "cell", "noise_mode", "role", "point_index", "replication"]].to_numpy()))
    for p in purchases.itertuples(index=False):
        for noise in (cfg["noise_modes"] if p.role == "audit" else ["shared_fit"]):
            assert (p.seed, p.mechanism, p.cell, noise, p.role, p.point_index, p.replication) in query_keys
    registry_hash = hashlib.sha256(json.dumps(json.loads((OUT / "selected_parameters.json").read_text()),
                                             sort_keys=True, allow_nan=False).encode()).hexdigest()
    for seed in expected:
        lock = json.loads((directory / "model_locks" / ("seed_%d.json" % seed)).read_text())
        assert not lock["audit_observations_seen"] and lock["registry_sha256"] == registry_hash
    primary, secondary, contrasts = [], [], []
    for contract, modes in cfg["primary_contracts"].items():
        pivot = rows[(rows.contract == contract) & rows.noise_mode.isin(modes)].groupby(["seed", "method"]).response_mae_kwh.mean().unstack()
        for candidate in ("safe", "hierarchical", "stability", "cellwise_observed", "family_audit", "target72_unchecked", "target108_unchecked", "target144_unchecked"):
            values = paired(pivot[candidate].to_numpy(), pivot.v12_gray7.to_numpy(), .01, 2)
            record = dict(contract=contract, candidate=candidate, reference="v12_gray7", phase=phase,
                          family="physical_v14_two_contracts" if candidate == "safe" else "diagnostic_unadjusted", **values)
            (primary if candidate == "safe" else secondary).append(record)
            if candidate == "safe":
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
    harm = {m: int(((pivot[m]-pivot.frozen_base)>1e-12).sum()) for m in ("v12_gray7", "hierarchical", "safe")}
    inventory = baseline_inventory(cfg, phase, rows)
    return dict(passed=True, seeds=len(expected), performance_rows=len(rows), primary=primary,
                complete_baseline_inventory=inventory,
                exact_cost_and_unique_ledger=True, no_covered_event_harm=True, constraints_and_anchors=True,
                pre_audit_locks=True, support_fallback_rate=float(routes[routes.method == "safe"].fallback.mean()),
                continuous_MAE_harm_vs_frozen=harm,
                certificate_harm_count=int(certificates.harmful_adoption.sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["development", "selection", "final"], required=True)
    args = parser.parse_args()
    cfg = json.loads((HERE / "protocol.json").read_text())
    result = audit_phase(cfg, args.phase)
    calibration = calibration_audit(cfg)
    before = json.loads((OUT / "baseline_preservation_before.json").read_text())
    for name, digest in before.items():
        assert sha(ROOT / name) == digest
    result["historical_files_unchanged"] = len(before)
    result["calibration"] = calibration
    result["historical_v13_exact_comparator"] = "NOT_VERIFIED_PENDING_ORIGINAL_SOURCE"
    result["promotion"] = {r["contract"]: (bool(r["performance_gate_passed"] and calibration["passed"])
                                        if args.phase == "final" else False) for r in result["primary"]}
    result["promotion_scope"] = "conditional_simulator_contract_only" if args.phase == "final" else "development_only"
    write(OUT / args.phase / "INDEPENDENT_VERIFICATION.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
