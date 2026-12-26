"""Score hourly OPSD imports with the original TwinResolve v14 and v15 trees."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from infer_household import household_features, predict

HERE = Path(__file__).resolve().parent
CONTRACTS = {
    14: json.loads((HERE / "v14/twin/external_contract.json").read_bytes()),
    15: json.loads((HERE / "config/v15_external_contract.json").read_bytes()),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def meter_increment(frame, column):
    value = pd.to_numeric(frame[column], errors="coerce")
    marked = (
        frame.interpolated.fillna("")
        .str.lower()
        .str.contains(column.lower(), regex=False)
    )
    clean = value.where(~marked)
    delta = clean.diff()
    valid = clean.notna() & clean.shift(1).notna() & np.isfinite(delta) & (delta >= 0.0)
    return delta.where(valid)


def frame_before(path, version):
    contract = CONTRACTS[version]
    """Read timestamps first, then only meter rows earlier than the allowed year."""
    if sha(path) != contract["csv_sha256"]:
        raise ValueError("sealed OPSD hash mismatch")
    times = pd.to_datetime(
        pd.read_csv(path, usecols=["utc_timestamp"]).utc_timestamp, utc=True
    )
    if times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError("source clocks must be ordered and unique")
    cutoff = (
        pd.Timestamp("2019-01-01", tz="UTC")
        if version == 14
        else pd.Timestamp(contract["final_stop"])
    )
    nrows = int(times.searchsorted(cutoff))
    columns = ["utc_timestamp", "interpolated"] + [
        s + "_grid_import" for s in contract["selected_sites"]
    ]
    frame = pd.read_csv(path, usecols=columns, nrows=nrows)
    frame.utc_timestamp = pd.to_datetime(frame.utc_timestamp, utc=True)
    if frame.utc_timestamp.max() >= cutoff:
        raise ValueError("Source extends past the selected block")
    lo = pd.Timestamp("2015-12-01", tz="UTC")
    frame = frame[frame.utc_timestamp >= lo].set_index("utc_timestamp")
    grid = pd.date_range(lo, cutoff - pd.Timedelta(hours=1), freq="h")
    return frame.reindex(grid).rename_axis("utc_timestamp")


def evaluate(model, path, calendar):
    version = 14 if model["prepared_name"].endswith("_2018") else 15
    frame = frame_before(path, version)
    if model["condition"] not in CONTRACTS[version]["selected_sites"]:
        raise ValueError("Site is outside the registered split")
    first = (
        pd.Timestamp("2018-01-01", tz="UTC")
        if version == 14
        else pd.Timestamp(CONTRACTS[15]["final_start"])
    )
    target = meter_increment(frame, model["condition"] + "_grid_import")
    start = target.index.get_loc(first)
    x = household_features(target, calendar)[start - 24 :]
    raw, centers = predict(model, x)
    y = target.to_numpy()[start:]
    valid = np.isfinite(y)
    if (
        len(y) != (8760 if version == 14 else 4344)
        or valid.sum() != model["n_observed"]
    ):
        raise ValueError("Unexpected coverage of the evaluation block")
    digest = hashlib.sha256(centers.astype("<f8").tobytes()).hexdigest()
    return centers, {
        "checked_centers": len(centers),
        "exact_center_match": digest == model["centers_sha256"],
        "observed_hours": int(valid.sum()),
        "base_mae_kwh": float(np.mean(np.abs(y[valid] - raw[24:][valid]))),
        "center_mae_kwh": float(np.mean(np.abs(y[valid] - centers[24:][valid]))),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--site", choices=[3, 4, 5, 6], required=True, type=int)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--features", type=Path, help="JSON rows of 23 features, null for missing"
    )
    mode.add_argument(
        "--evaluate", type=Path, help="Original OPSD 60-minute single-index CSV"
    )
    args = ap.parse_args()
    suffix = "2018" if args.site in (5, 6) else "final"
    name = f"DE_KN_residential{args.site}_{suffix}"
    model = json.loads((args.weights / (name + ".json")).read_bytes())
    if model["prepared_name"] != name:
        ap.error("Wrong site")
    if args.evaluate:
        calendar = json.loads((args.weights / "calendar.json").read_bytes())
        _, result = evaluate(model, args.evaluate, calendar)
    else:
        x = (
            json.loads(args.features.read_bytes())
            if args.features
            else np.zeros((1, 23))
        )
        raw, adjusted = predict(model, x)
        result = {"base_kwh": raw.tolist(), "center_kwh": adjusted.tolist()}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
