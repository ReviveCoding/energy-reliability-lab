"""Replay the two frozen TwinResolve v10 household point forecasts."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ["household_2009_winter", "household_2010_summer"]
UCI_SHA256 = "9f84b46ade8a2d8e1286ec4b2b6c2987a45a755c59f263be3b3b3d10dfbda3ff"


def predict(model, features):
    """Return unadjusted and bias-corrected forecasts in kW."""
    x = np.asarray(features, dtype=float)
    if (
        x.ndim != 2
        or x.shape[1] != model["n_features"]
        or len(x) == 0
        or np.isinf(x).any()
    ):
        raise ValueError("Expected rows of 23 finite features or missing values")
    y = np.full(len(x), model["baseline"])
    for tree in model["trees"]:
        for i, row in enumerate(x):
            node = tree[0]
            while len(node) > 1:
                col, threshold, missing_left, left, right = node
                value = row[col]
                take_left = missing_left if np.isnan(value) else value <= threshold
                node = tree[left if take_left else right]
            y[i] += node[0]
    return y, y + model["bias"]


def household_hourly(path):
    with zipfile.ZipFile(path) as z, z.open("household_power_consumption.txt") as f:
        df = pd.read_csv(
            f,
            sep=";",
            usecols=["Date", "Time", "Global_active_power"],
            na_values=["?"],
        )
    time = pd.to_datetime(df.Date + " " + df.Time, format="%d/%m/%Y %H:%M:%S")
    if time.duplicated().any() or not time.is_monotonic_increasing:
        raise ValueError("invalid original timestamp order")
    s = pd.Series(
        pd.to_numeric(df.Global_active_power, errors="raise").to_numpy(), index=time
    )
    grouped = s.resample("1h").agg(["mean", "count"])
    target = grouped["mean"].where(grouped["count"] == 60)
    return target


def household_features(target, calendar):
    # Hourly target at j covers [j,j+1h); its final is available at j+24h.
    # Shift operations preserve missing hours rather than compressing delay.
    x = pd.DataFrame(index=target.index)
    for lag in [24, 25, 26, 30, 36, 48, 72, 168]:
        x[f"lag_{lag}"] = target.shift(lag)
    matured = target.shift(24)
    for window in [6, 24, 168]:
        x[f"mean_{window}"] = matured.rolling(window, min_periods=1).mean()
        x[f"std_{window}"] = matured.rolling(window, min_periods=2).std()
        x[f"n_{window}"] = matured.rolling(window, min_periods=1).count()
    hour = target.index.hour.to_numpy()
    weekday = target.index.dayofweek.to_numpy()
    day = target.index.dayofyear.to_numpy()
    # Tiny differences in trigonometric functions can flip a tree split.
    for label, value in [("hour", hour), ("weekday", weekday), ("annual", day)]:
        pairs = np.array(calendar[label], dtype=float)[value]
        x[label + "_sin"] = pairs[:, 0]
        x[label + "_cos"] = pairs[:, 1]
    return x.to_numpy(float)


def evaluate(model, source, calendar):
    if hashlib.sha256(source.read_bytes()).hexdigest() != UCI_SHA256:
        raise ValueError("Expected the registered UCI source archive")
    target = household_hourly(source)
    start = target.index.get_loc(pd.Timestamp(model["test_start_time"]))
    stop = start + model["evaluation_calendar_origins"]
    features = household_features(target, calendar)[start - 24 : stop]
    raw, adjusted = predict(model, features)
    folder = Path(__file__).resolve().parent / "baseline/v10/twinresolve/prepared_final"
    with np.load(folder / (model["condition"] + ".npz"), allow_pickle=False) as z:
        expected = z["centers"]
    np.testing.assert_allclose(adjusted, expected, rtol=0, atol=1e-8)
    labels = target.to_numpy()[start:stop]
    observed = np.isfinite(labels)
    if observed.sum() != model["evaluation_observed"]:
        raise ValueError("Unexpected number of observed targets")
    return {
        "checked_centers": len(expected),
        "max_abs_error_kw": float(np.max(np.abs(adjusted - expected))),
        "observed_hours": int(observed.sum()),
        "base_mae_kw": float(np.mean(np.abs(labels[observed] - raw[24:][observed]))),
        "center_mae_kw": float(
            np.mean(np.abs(labels[observed] - adjusted[24:][observed]))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--block", choices=NAMES, default=NAMES[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--features", type=Path, help="JSON array of rows with null for missing values"
    )
    mode.add_argument("--evaluate", type=Path, help="Original UCI data ZIP")
    args = parser.parse_args()
    model = json.loads((args.weights / (args.block + ".json")).read_bytes())
    if model["condition"] != args.block:
        parser.error("Incorrect model file")
    if args.evaluate:
        calendar = json.loads((args.weights / "calendar.json").read_bytes())
        result = evaluate(model, args.evaluate, calendar)
    else:
        x = (
            json.loads(args.features.read_bytes())
            if args.features
            else np.zeros((1, 23))
        )
        raw, adjusted = predict(model, x)
        result = {"base_kw": raw.tolist(), "center_kw": adjusted.tolist()}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
