from __future__ import annotations
import os
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
from scipy.stats import t
from methods import run_stream, common_reference_diagnostic, original

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def summarize(frame):
    groups = ["track", "scenario", "method"]
    metrics = [c for c in frame.select_dtypes(include="number") if c != "seed"]
    return frame.groupby(groups)[metrics].agg(["mean", "std"]).reset_index()


def paired(frame):
    rows = []
    pairs = [("fixed_support", "fixed_raw"),
             ("shared_replace_support", "shared_replace_raw"),
             ("tail_replace_support", "shared_replace_support"),
             ("tail_trust_support", "tail_replace_support"),
             ("tail_trust_support", "tail_wait_support"),
             ("tail_trust_support", "shared_replace_support"),
             ("tail_trust_support", "fixed_support"),
             ("tail_trust_half_gain_support", "tail_trust_support")]
    for (track, scenario), group in frame.groupby(["track", "scenario"]):
        for candidate, control in pairs:
            a = group[group.method == candidate].set_index("seed")
            b = group[group.method == control].set_index("seed")
            for metric in ("mean_interval_score", "coverage_error_abs", "mean_width"):
                delta = (a[metric] - b[metric]).sort_index().to_numpy()
                n = len(delta)
                half = t.ppf(0.975, n-1) * delta.std(ddof=1) / np.sqrt(n)
                rows.append({"track": track, "scenario": scenario, "candidate": candidate,
                             "control": control, "metric": metric,
                             "mean_difference": delta.mean(), "t95_lower": delta.mean()-half,
                             "t95_upper": delta.mean()+half, "wins": int((delta < -1e-12).sum()),
                             "ties": int((np.abs(delta) <= 1e-12).sum()), "n": n})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "results")
    ap.add_argument("--data", type=Path, default=ROOT / "data/appliances_energy.csv")
    ap.add_argument("--seed-limit", type=int, default=None, help="smoke checks only; full protocol is 10 seeds")
    args = ap.parse_args()
    started = time.perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "per_seed.csv").exists():
        raise FileExistsError("Use a fresh output directory to preserve completed results")
    ppath = HERE / "protocol.json"
    content = ppath.read_bytes()
    config = json.loads(content)
    lock = {"protocol_sha256": hashlib.sha256(content).hexdigest(),
            "recorded_before_evaluation_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in (HERE / "methods.py", HERE / "run.py")},
            "input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest()}
    (out / "protocol_lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    (out / "protocol.json").write_bytes(content)
    uci = original.uci_track(args.data)
    uci[5].to_csv(out / "uci_fixed_base_predictions.csv", index=False)
    (out / "data_metadata.json").write_text(json.dumps(uci[4], indent=2) + "\n")
    rows, diagnostics, issue_rows, event_rows = [], [], [], []
    seeds = config["seeds"][:args.seed_limit]
    for seed in seeds:
        tracks = {"synthetic_dynamics": original.synthetic_track(seed + config["synthetic_seed_offset"], 24),
                  "uci_energy_with_simulated_releases": uci[:4]}
        for track, (cal, y, scale, centers) in tracks.items():
            rng = np.random.default_rng(61000 + config["revision_rng_offset"] + seed +
                                        (1000 if track.startswith("uci") else 0))
            cr = original.simulated_revisions(cal, rng, config)
            rev = original.simulated_revisions(y, rng, config)
            for scenario in config["scenarios"]:
                for method in config["methods"]:
                    keep = seed == 0
                    stats, issues, events = run_stream(cal, cr, y, rev, config, method,
                                                       scenario, scale, centers, keep)
                    key = {"seed": seed, "track": track, "scenario": scenario, "method": method}
                    rows.append(key | stats)
                    issue_rows.extend(key | x for x in issues)
                    # Retain a complete trace only for the main learned-trust arm.
                    if method == "tail_trust_support":
                        event_rows.extend(key | x for x in events)
                common = pd.DataFrame(common_reference_diagnostic(cal, cr, y, rev, config,
                                                                   scenario, scale, centers))
                for stage, g in common.groupby("stage"):
                    diagnostics.append({"seed": seed, "track": track, "scenario": scenario,
                                        "stage": int(stage), "n_matured": len(g),
                                        **{k: float(g[k].mean()) for k in
                                           ("raw_categorical_brier", "trusted_categorical_brier",
                                            "nominal_categorical_brier", "beta")}})
        print(f"Twin v2 seed {seed} finished", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_seed.csv", index=False)
    agg = summarize(df)
    agg.columns = ["_".join(str(v) for v in c if v) if isinstance(c, tuple) else c for c in agg.columns]
    agg.to_csv(out / "aggregate.csv", index=False)
    paired(df).to_csv(out / "paired_comparisons.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(out / "common_reference_risk.csv", index=False)
    pd.DataFrame(issue_rows).to_csv(out / "issuance_seed0.csv", index=False)
    pd.DataFrame(event_rows).to_csv(out / "events_seed0_main.csv", index=False)
    checks = {"max_accounting_error": float(df.max_accounting_error.max()),
              "max_finite_identity_error": float(df.finite_identity_error.max()),
              "max_drained_accounting_error": float(df.drained_accounting_error.max()),
              "max_hint_event_mass": float(df.max_hint_event_mass.max()),
              "support_violations_of_projected_uci": float(df[df.method.str.endswith("_support") &
                                      df.track.str.startswith("uci")].support_violation_rate.max())}
    assert checks["max_accounting_error"] < 1e-9
    assert checks["max_finite_identity_error"] < 1e-10
    assert checks["max_drained_accounting_error"] < 1e-9
    assert checks["max_hint_event_mass"] <= 1 + 1e-12
    assert checks["support_violations_of_projected_uci"] == 0
    result = {**lock, "rows": len(df), "seeds": seeds, "checks": checks,
              "elapsed_seconds": time.perf_counter() - started,
              "uci_reuses_previously_inspected_holdout": True,
              "new_synthetic_seed_offset": config["synthetic_seed_offset"],
              "original_files_modified": False,
              "units": {"synthetic": "normalized residual units", "uci": "Wh"}}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": "completed", "rows": len(df), "checks": checks}))


if __name__ == "__main__":
    main()
