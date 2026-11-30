"""Shared utilities; v1 is imported read-only without bytecode writes."""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import sys
sys.dont_write_bytecode = True
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[1]
spec = importlib.util.spec_from_file_location("market_signal_v1_readonly", LAB / "market_signal" / "run.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def check_lock():
    expected = json.loads((ROOT / "protocol_lock.json").read_text())
    actual = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in expected}
    if actual != expected:
        raise ValueError("Protocol/config differs from frozen lock")
    return actual


def aggregates(rows, groups, metrics):
    result = []
    for key, frame in pd.DataFrame(rows).groupby(groups, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, key))
        row["n_seeds"] = len(frame)
        for metric in metrics:
            values = frame[metric].dropna().to_numpy(float) if metric in frame else np.array([])
            if len(values):
                row[metric + "_mean"] = float(values.mean())
                row[metric + "_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.
            else:
                row[metric + "_mean"] = None
                row[metric + "_sd"] = None
        result.append(row)
    return result


def paired(rows, groups, references, metrics):
    result = []
    for key, frame in pd.DataFrame(rows).groupby(groups, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for reference in references:
            base = frame[frame.method == reference].set_index("seed")
            for method, sub in frame.groupby("method"):
                if method == reference or not len(base):
                    continue
                sub = sub.set_index("seed")
                ids = sub.index.intersection(base.index)
                row = dict(zip(groups, key))
                row.update(method=method, reference=reference, n_pairs=len(ids))
                for metric in metrics:
                    if metric not in frame:
                        continue
                    a = sub.loc[ids, metric].to_numpy(float)
                    b = base.loc[ids, metric].to_numpy(float)
                    good = np.isfinite(a) & np.isfinite(b)
                    d = a[good] - b[good]
                    if not len(d):
                        continue
                    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.
                    row[metric + "_difference"] = float(d.mean())
                    row[metric + "_relative_percent"] = float(100 * d.mean() / b[good].mean()) if b[good].mean() else None
                    row[metric + "_descriptive_low"] = float(d.mean() - half)
                    row[metric + "_descriptive_high"] = float(d.mean() + half)
                    row[metric + "_wins"] = int(np.sum(d < -1e-12))
                    row[metric + "_ties"] = int(np.sum(np.abs(d) <= 1e-12))
                result.append(row)
    return result
