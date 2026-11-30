"""Independently reconstruct stored metrics and replay one frozen seed."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deviceguard_v2 import digest_geometry, run_seed


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=root / "results")
    args = parser.parse_args()
    config = json.loads((root / "protocol.json").read_text())
    manifest = json.loads((args.output / "manifest.json").read_text())
    details = json.loads((args.output / "details.json").read_text())
    frame = pd.read_csv(args.output / "all_runs.csv")
    households = pd.read_csv(args.output / "household_metrics.csv")
    keys = ["seed", "scenario", "representation", "method"]
    expected = len(config["seeds"]) * len(config["scenarios"]) * len(config["representations"]) * len(config["methods"])
    assert len(frame) == expected and not frame.duplicated(keys).any()
    assert len(households) == expected * config["households"]["unseen_test"]
    indexed = frame.set_index(keys)
    errors = []
    for key, group in households.groupby(keys):
        stored = indexed.loc[key]
        state = group[["mse_normal", "mse_stale", "mse_missing"]].mean().to_numpy()
        reference = group[["public_reference_mse_normal", "public_reference_mse_stale", "public_reference_mse_missing"]].mean().to_numpy()
        reconstructed = {"mse_normal": state[0], "mse_stale": state[1], "mse_missing": state[2],
                         "mse_mean": state.mean(), "mse_worst": state.max(),
                         "mse_weighted": np.dot(config["train_state_weights"], state),
                         "household_p95_worst_mse": group.mse_worst.quantile(.95),
                         "excess_vs_public_worst": (state - reference).max()}
        errors.extend(abs(stored[name] - value) for name, value in reconstructed.items())
    reconstruction_error = float(max(errors))
    assert reconstruction_error < 1e-9
    for seed, item in details.items():
        public_ids = sum(item["public_ids"].values(), [])
        one = item["representations"][config["representations"][0]]
        private_ids = []
        for private in one["private_results"].values():
            private_ids.extend(private["train_ids"] + private["test_ids"])
        assert len(set(public_ids + private_ids)) == len(public_ids + private_ids)
        refs = []
        for representation, trace in item["representations"].items():
            geometry = trace["public_geometry"]["geometries"]
            digest = digest_geometry(geometry)
            assert digest == trace["frozen_geometry_sha256"]
            assert all(v["unchanged_geometry_sha256"] == digest for v in trace["private_results"].values())
            refs.append(trace["public_statewise_reference_weights"])
        np.testing.assert_allclose(refs[0], refs[1], atol=1e-12, rtol=1e-12)
    current_source = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                      for name in manifest["source_sha256"]}
    assert current_source == manifest["source_sha256"]
    assert hashlib.sha256((root / "protocol.json").read_bytes()).hexdigest() == manifest["protocol_sha256"]
    original = root.parents[1] / "deviceguard" / "deviceguard.py"
    copied_reference_matches = None
    if original.exists():
        copied_reference_matches = original.read_bytes() == (root / "reference_v1.py").read_bytes()
        assert copied_reference_matches
    # A single prespecified first seed provides an end-to-end replay without
    # repeating the complete study or selecting a favorable seed.
    replay = run_seed(config["seeds"][0], config)
    replay_frame = pd.DataFrame(replay["rows"]).set_index(keys)
    saved = indexed.loc[replay_frame.index]
    numeric = replay_frame.select_dtypes(include=[np.number]).columns
    difference = np.abs(replay_frame[numeric].to_numpy() - saved[numeric].to_numpy())
    replay_error = float(np.nanmax(difference))
    assert replay_error < 1e-8
    result = {"passed": True, "evaluated_models": len(frame), "household_rows": len(households),
              "household_metric_reconstruction_max_abs_error": reconstruction_error,
              "all_public_protected_test_splits_disjoint": True,
              "same_public_reference_across_representations": True,
              "geometry_unchanged_across_private_scenarios": True,
              "source_and_protocol_hashes_match": True,
              "copied_mechanism_matches_untouched_original": copied_reference_matches,
              "replayed_seed": config["seeds"][0], "replay_max_abs_error_after_csv_rounding": replay_error}
    (args.output / "verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
