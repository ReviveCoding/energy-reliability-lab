"""Run the frozen CPU pilot, retaining every prespecified seed and method."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
from deviceguard import run_seed, privacy_bound


def summarize(frame):
    metrics = [c for c in frame if c.startswith("mse_") or c.startswith("household_p95") or c == "clipping_rate"]
    aggregate = frame.groupby(["scenario", "method"])[metrics].agg(["mean", "std"]).reset_index()
    aggregate.columns = ["_".join(x).rstrip("_") for x in aggregate.columns]
    paired = []
    for scenario in frame.scenario.unique():
        ff = frame[frame.scenario == scenario]
        for metric in ["mse_worst", "mse_mean", "household_p95_worst_mse"]:
            pivot = ff.pivot(index="seed", columns="method", values=metric)
            for control in ["identity", "isotropic_public_tuned", "mean_output", "public_refit_all"]:
                delta = (pivot["worst_output"] - pivot[control]).to_numpy()
                se = delta.std(ddof=1) / np.sqrt(len(delta))
                half = t.ppf(.975, len(delta) - 1) * se
                paired.append({"scenario": scenario, "candidate": "worst_output", "control": control,
                               "metric": metric, "n_seeds": len(delta), "mean_difference": delta.mean(),
                               "ci95_low": delta.mean() - half, "ci95_high": delta.mean() + half,
                               "wins": int(np.sum(delta < 0)),
                               "mean_percent_change": float(100 * np.mean(delta / pivot[control].to_numpy()))})
    return aggregate, pd.DataFrame(paired)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    ap.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    args = ap.parse_args()
    config_bytes = args.protocol.read_bytes()
    config = json.loads(config_bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, traces = [], {}
    started = time.perf_counter()
    for seed in config["seeds"]:
        seed_rows, trace = run_seed(seed, config)
        rows.extend(seed_rows)
        traces[str(seed)] = trace
        print(f"completed seed {seed}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "all_runs.csv", index=False)
    aggregate, paired = summarize(frame)
    aggregate.to_csv(args.output / "aggregate.csv", index=False)
    paired.to_csv(args.output / "paired_comparisons.csv", index=False)
    pc = config["private_mechanism"]
    privacy = privacy_bound(pc["poisson_probability"], pc["noise_multiplier"], pc["steps"], pc["delta"],
                            pc["rdp_integer_orders"][1])
    manifest = {"protocol_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "runtime_seconds": time.perf_counter() - started, "n_evaluated_models": len(frame),
                "data_kind": config["data_kind"], "privacy_per_single_run": privacy,
                "privacy_composition_warning": "Shared-noise common random numbers are for synthetic comparisons only. Real joint releases require fresh independent secret randomness and composition, or a valid joint/conditional mechanism analysis; marginal per-arm epsilons alone do not justify composition under shared noise.",
                "result_units": "Squared target units after public-only target standardization",
                "configuration": config}
    manifest["shared_noise_scope"] = 'Methods share Gaussian base draws as common random numbers only for synthetic comparisons. Marginal per-arm epsilon values cannot simply be composed for arbitrary shared-noise joint releases, because correlated noise may cancel. Real releases require fresh independent secret randomness or a valid joint or conditional mechanism analysis.'
    manifest["software"] = {"python": platform.python_version(), "numpy": np.__version__,
                            "scipy": scipy.__version__, "pandas": pd.__version__}
    manifest["simulation_randomness_scope"] = (
        "Public deterministic seeds reproduce synthetic experiments. The formal epsilon is for a randomized "
        "mechanism with secret randomness; it is not a real-private-release guarantee for this seed-revealing harness.")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (args.output / "details.json").write_text(json.dumps(traces, indent=2))
    public_rows = []
    for method in config["private_arms"]:
        values = np.array([trace["geometry"][method]["total"] for trace in traces.values()])
        public_rows.append({"method": method,
                            "mean_public_max_distortion": float(values.max(axis=1).mean()),
                            "mean_public_average_distortion": float(values.mean())})
    pd.DataFrame(public_rows).to_csv(args.output / "public_objectives.csv", index=False)
    source_root = Path(__file__).resolve().parent
    sources = ["protocol.json", "protocol_notes.md", "deviceguard.py", "run.py", "test_deviceguard.py"]
    hashes = {name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in sources}
    (args.output / "source_sha256.json").write_text(json.dumps(hashes, indent=2))
    print(json.dumps(manifest["privacy_per_single_run"]))
    print(aggregate[["scenario", "method", "mse_worst_mean", "mse_mean_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
