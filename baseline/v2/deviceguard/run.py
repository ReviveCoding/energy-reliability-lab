"""Run the frozen v2 synthetic experiment and retain all prespecified arms."""
import os
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import t

from deviceguard_v2 import run_seed
from reference_v1 import privacy_bound


ROOT = Path(__file__).resolve().parent
SOURCES = ("protocol.json", "protocol_notes.md", "reference_v1.py", "deviceguard_v2.py", "run.py", "test_v2.py")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(config):
    pc, rc = config["private_mechanism"], config["rollout_selection"]
    if pc["steps"] != rc["steps"]:
        raise ValueError("public and private rollout lengths must match the frozen design")
    if config["ridge_penalty"] != .001:
        raise ValueError("the preserved ridge reference uses the prespecified penalty .001")
    if len(set(config["seeds"])) != len(config["seeds"]) or len(config["seeds"]) < 2:
        raise ValueError("at least two distinct simulation seeds are required")
    if not np.isclose(sum(config["train_state_weights"]), 1):
        raise ValueError("within-household state weights must sum to one")
    if pc["fixed_public_normalizer"] != pc["poisson_probability"] * config["households"]["protected_train"]:
        raise ValueError("unexpected fixed public normalizer for this experiment")


def difference_record(differences, control_values, **metadata):
    differences = np.asarray(differences, dtype=float)
    n = len(differences)
    standard_error = float(differences.std(ddof=1) / np.sqrt(n))
    half_width = float(t.ppf(.975, n - 1) * standard_error)
    mean = float(differences.mean())
    return {**metadata, "n_seeds": n, "mean_difference": mean,
            "ci95_low": mean - half_width, "ci95_high": mean + half_width,
            "wins": int(np.sum(differences < 0)),
            "mean_percent_change": (float(100 * np.mean(differences / np.asarray(control_values)))
                                    if np.all(np.asarray(control_values) > 0) else None)}


def summarize(frame):
    metrics = [c for c in frame if c.startswith("mse_") or c.startswith("household_p95")
               or c.startswith("weather_slope") or c.startswith("missing_")
               or c.startswith("excess_vs_public") or c.startswith("public_reference_mse") or c == "clipping_rate"]
    aggregate = frame.groupby(["scenario", "representation", "method"])[metrics].agg(["mean", "std"]).reset_index()
    aggregate.columns = ["_".join(x).rstrip("_") for x in aggregate.columns]
    paired_geometry, paired_representation = [], []
    metrics_for_tests = ["mse_worst", "mse_mean", "mse_weighted", "mse_normal", "mse_stale", "mse_missing",
                         "household_p95_worst_mse", "excess_vs_public_worst"]
    comparisons = [("rollout_diagonal", "rollout_isotropic"), ("rollout_diagonal", "one_step_diagonal"),
                   ("rollout_diagonal", "identity"), ("rollout_isotropic", "one_step_isotropic"),
                   ("rollout_diagonal", "public_refit_all"), ("rollout_diagonal", "identity_shrink50"),
                   ("rollout_diagonal", "small_radius")]
    for (scenario, representation), group in frame.groupby(["scenario", "representation"]):
        for metric in metrics_for_tests:
            pivot = group.pivot(index="seed", columns="method", values=metric)
            for candidate, control in comparisons:
                paired_geometry.append(difference_record(
                    pivot[candidate] - pivot[control], pivot[control], scenario=scenario,
                    representation=representation, metric=metric, candidate=candidate, control=control))
    for (scenario, method), group in frame.groupby(["scenario", "method"]):
        for metric in metrics_for_tests:
            pivot = group.pivot(index="seed", columns="representation", values=metric)
            paired_representation.append(difference_record(
                pivot["state_interaction"] - pivot["shared_slope"], pivot["shared_slope"],
                scenario=scenario, method=method, metric=metric,
                candidate="state_interaction", control="shared_slope"))
    return aggregate, pd.DataFrame(paired_geometry), pd.DataFrame(paired_representation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=ROOT / "protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text())
    validate(config)
    protocol_hash = sha256(args.protocol)
    locked = json.loads((ROOT / "PROTOCOL_LOCK.json").read_text())
    if protocol_hash != locked["protocol_sha256"]:
        raise ValueError("protocol differs from the pre-run lock")
    source_hashes_before = {name: sha256(ROOT / name) for name in SOURCES}
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "all_runs.csv").exists():
        raise FileExistsError("use a fresh --output directory; do not overwrite a completed run")
    (args.output / "RUN_START.json").write_text(json.dumps({
        "started_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": protocol_hash,
        "source_sha256": source_hashes_before, "protocol_lock": locked,
    }, indent=2))
    start = time.perf_counter()
    rows, households, candidates, audits, details = [], [], [], [], {}
    for seed in config["seeds"]:
        one = time.perf_counter()
        result = run_seed(seed, config)
        rows.extend(result["rows"])
        households.extend(result["household_rows"])
        candidates.extend(result["candidates"])
        audits.extend(result["public_audit"])
        details[str(seed)] = {"representations": result["traces"], "public_ids": result["public_ids"],
                              "all_splits_disjoint": result["all_splits_disjoint"]}
        print(f"completed seed {seed}, elapsed {time.perf_counter() - one:.2f} s", flush=True)
    frame = pd.DataFrame(rows)
    aggregate, paired_geometry, paired_representation = summarize(frame)
    outputs = {
        "all_runs.csv": frame, "aggregate.csv": aggregate,
        "paired_geometry.csv": paired_geometry, "paired_representation.csv": paired_representation,
        "household_metrics.csv": pd.DataFrame(households), "public_candidates.csv": pd.DataFrame(candidates),
        "public_audit.csv": pd.DataFrame(audits),
    }
    for name, output in outputs.items():
        output.to_csv(args.output / name, index=False, float_format="%.12g")
    # Machine-readable summaries accompany CSVs.
    (args.output / "aggregate.json").write_text(aggregate.to_json(orient="records", indent=2, double_precision=12))
    (args.output / "paired_geometry.json").write_text(paired_geometry.to_json(orient="records", indent=2, double_precision=12))
    (args.output / "paired_representation.json").write_text(paired_representation.to_json(orient="records", indent=2, double_precision=12))
    (args.output / "details.json").write_text(json.dumps(details, indent=2))
    source_hashes_after = {name: sha256(ROOT / name) for name in SOURCES}
    if source_hashes_before != source_hashes_after:
        raise RuntimeError("a source file changed during the frozen run")
    pc = config["private_mechanism"]
    manifest = {
        "protocol_sha256": protocol_hash, "protocol_lock": locked,
        "runtime_seconds": time.perf_counter() - start,
        "n_evaluated_models": len(frame), "n_household_result_rows": len(households),
        "n_public_candidate_rows": len(candidates), "n_public_audit_rows": len(audits),
        "privacy_per_single_randomized_run": privacy_bound(
            pc["poisson_probability"], pc["noise_multiplier"], pc["steps"], pc["delta"], pc["rdp_integer_orders"][1]),
        "simulation_randomness_scope": "Public deterministic seeds and private diagnostics are synthetic-only. The nominal accountant describes a randomized recipe with secret randomness, not this public-seed harness.",
        "shared_noise_scope": "Common random numbers are used only for synthetic comparisons. Arbitrary actual-private joint releases with shared noise cannot be justified by composing marginal epsilon values; use independent secret randomness plus composition, or a valid joint/conditional analysis.",
        "geometry_scope": "Only public fit/train/validation data affect geometry. Public audit and all private data are excluded. Frozen geometry is reused unchanged across private scenarios.",
        "result_units": "Squared target units after public-fit-only standardization; slopes are returned to raw units.",
        "inference_scope": config["inference"], "data_kind": config["data_kind"],
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__},
        "blas_thread_environment": {key: os.environ[key] for key in
                                     ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "source_sha256": source_hashes_before, "configuration": config,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.output / "source_sha256.json").write_text(json.dumps(source_hashes_before, indent=2))
    result_hashes = {p.name: sha256(p) for p in args.output.iterdir() if p.is_file() and p.name != "result_sha256.json"}
    (args.output / "result_sha256.json").write_text(json.dumps(result_hashes, indent=2))
    print(json.dumps({"n_models": len(frame), "runtime_seconds": manifest["runtime_seconds"],
                      "epsilon": manifest["privacy_per_single_randomized_run"]["epsilon"]}), flush=True)


if __name__ == "__main__":
    main()
