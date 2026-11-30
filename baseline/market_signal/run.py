#!/usr/bin/env python3
"""Reproducible CPU pilots. See PROTOCOL.md before interpreting results."""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parent
PATHS = ("normal", "delayed", "missing", "outage_recovery")
ARMS = {"none": np.array([1., 0., 0.]),
        "A": np.array([1., 1., 0.]),
        "B": np.array([1., 0., 1.]),
        "AB": np.array([1., .5, .5])}


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def normalize_rows(a):
    a = np.asarray(a, float)
    return a / a.sum(axis=-1, keepdims=True)


def summarize(rows, groups, metrics):
    df = pd.DataFrame(rows)
    out = []
    for key, sub in df.groupby(groups, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        r = dict(zip(groups, key))
        r["n_seeds"] = len(sub)
        for metric in metrics:
            vals = sub[metric].to_numpy(float)
            r[metric + "_mean"] = float(vals.mean())
            r[metric + "_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.
        out.append(r)
    return out


def paired_summary(rows, groups, reference, metrics):
    df = pd.DataFrame(rows)
    out = []
    for key, group in df.groupby(groups, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        base = group[group.method == reference].set_index("seed")
        for method, sub in group.groupby("method"):
            if method == reference:
                continue
            sub = sub.set_index("seed")
            common = sub.index.intersection(base.index)
            if not len(common):
                continue
            r = dict(zip(groups, key))
            r.update(method=method, reference=reference, n_pairs=len(common))
            for metric in metrics:
                delta = (sub.loc[common, metric] - base.loc[common, metric]).to_numpy(float)
                sd = float(delta.std(ddof=1)) if len(delta) > 1 else 0.
                half = 1.96 * sd / np.sqrt(len(delta))
                r[metric + "_difference"] = float(delta.mean())
                r[metric + "_seed_interval_low"] = float(delta.mean() - half)
                r[metric + "_seed_interval_high"] = float(delta.mean() + half)
            out.append(r)
    return out


class TinySharedNetwork:
    def __init__(self, n_features, hidden, seed):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0, .4 / np.sqrt(n_features), (n_features, hidden))
        self.b = np.zeros(hidden)
        self.V = rng.normal(0, .2 / np.sqrt(hidden), (hidden, 3))
        self.c = np.zeros(3)

    def copy(self):
        other = object.__new__(TinySharedNetwork)
        for k in ("W", "b", "V", "c"):
            setattr(other, k, getattr(self, k).copy())
        return other

    def predict(self, X):
        return np.tanh(X @ self.W + self.b) @ self.V + self.c

    def gradients(self, X, Y, weights, decay=0.):
        h = np.tanh(X @ self.W + self.b)
        pred = h @ self.V + self.c
        e = pred - Y
        loss = .5 * np.mean((e * e) @ weights)
        de = e * weights / len(X)
        dh = (de @ self.V.T) * (1 - h * h)
        grads = {"W": X.T @ dh + decay * self.W,
                 "b": dh.sum(0), "V": h.T @ de + decay * self.V,
                 "c": de.sum(0)}
        return loss, grads

    def step(self, X, Y, weights, lr, decay):
        _, grads = self.gradients(X, Y, weights, decay)
        for k, v in grads.items():
            setattr(self, k, getattr(self, k) - lr * v)


def construct_market_data(raw_features, delayed_features, source_cols, targets,
                          origins, train_cutoff, dev_cutoff, cfg, native=None,
                          persistence=None, dates=None):
    h = cfg["horizon_steps"]
    if h != 6:
        raise ValueError("This locked pilot supports only six 10-minute target steps; other horizons need a new protocol.")
    train = np.flatnonzero(origins + h - 1 < train_cutoff)
    dev = np.flatnonzero((origins >= train_cutoff) & (origins + h - 1 < dev_cutoff))
    test = np.flatnonzero(origins >= dev_cutoff)
    assert len(train) and len(dev) and len(test)
    assert origins[train].max() + h - 1 < train_cutoff
    assert origins[dev].max() + h - 1 < dev_cutoff
    xm, xs = raw_features[train].mean(0), raw_features[train].std(0)
    xs = np.maximum(xs, 1e-6)
    ym, ys = targets[train].mean(0), targets[train].std(0)
    ys = np.maximum(ys, 1e-6)
    normal = (raw_features - xm) / xs
    delayed = (delayed_features - xm) / xs
    missing = normal.copy()
    missing[:, source_cols] = 0.
    phases = origins % cfg["outage_period_steps"]
    outage = (phases >= cfg["outage_start"]) & (phases < cfg["outage_end"])
    recovery = normal.copy()
    recovery[np.ix_(outage, source_cols)] = 0.
    N = len(origins)
    views = np.stack([
        np.column_stack([normal, np.ones(N), np.zeros(N)]),
        np.column_stack([delayed, np.ones(N), np.ones(N)]),
        np.column_stack([missing, np.zeros(N), np.full(N, 2.)]),
        np.column_stack([recovery, (~outage).astype(float), 2 * outage])])
    meta = {"n_origins": N, "split_sizes": {"train": len(train), "development": len(dev), "test": len(test)},
            "train_cutoff_row": int(train_cutoff), "development_cutoff_row": int(dev_cutoff),
            "maximum_training_target_row": int(origins[train].max() + h - 1),
            "minimum_development_origin_row": int(origins[dev].min()),
            "maximum_development_target_row": int(origins[dev].max() + h - 1),
            "minimum_test_origin_row": int(origins[test].min()),
            "input_dimension": views.shape[2], "primary_metric": "standardized_target_MSE",
            "source_feature_indices": list(map(int, source_cols)),
            "target_units": "standardized_log1p_next_hour_Wh" if native is not None else "standardized_synthetic_load"}
    if dates is not None:
        meta.update(train_cutoff_timestamp=str(dates.iloc[train_cutoff]),
                    development_cutoff_timestamp=str(dates.iloc[dev_cutoff]),
                    first_test_origin=str(dates.iloc[origins[test[0]]]),
                    last_test_origin=str(dates.iloc[origins[test[-1]]]),
                    timezone="unspecified in source; no UTC conversion performed")
    return {"X": views, "Y": (targets - ym) / ys, "train": train, "dev": dev, "test": test,
            "target_mean": ym, "target_scale": ys, "metadata": meta, "native": native,
            "persistence": persistence, "origins": origins}


def synthetic_market(seed, cfg):
    if cfg["horizon_steps"] != 6:
        raise ValueError("This locked pilot supports only horizon_steps=6.")
    rng = np.random.default_rng(10000 + seed)
    n = cfg["synthetic_rows"]
    time_index = np.arange(n)
    phase = 2 * np.pi * time_index / 144
    weather, occupancy = np.zeros(n), np.zeros(n)
    for t in range(1, n):
        weather[t] = .95 * weather[t - 1] + rng.normal(0, .3)
        occupancy[t] = .82 * occupancy[t - 1] + rng.normal(0, .45)
    calendar = .8 * np.sin(phase) + .35 * np.cos(2 * phase)
    source = weather + rng.normal(0, .15, n)
    second = occupancy + .3 * weather + rng.normal(0, .1, n)
    load = 1.1 * calendar + .9 * weather + .7 * occupancy + .35 * weather * occupancy + rng.normal(0, .45, n)
    origins = np.arange(144, n - cfg["horizon_steps"] + 1)
    features = np.column_stack([
        load[origins - 1], load[origins - 6], load[origins - 144],
        np.array([load[t - 6:t].mean() for t in origins]),
        np.array([load[t - 24:t].mean() for t in origins]),
        np.sin(phase[origins]), np.cos(phase[origins]),
        source[origins - 1], second[origins - 1]])
    delayed = features.copy()
    delayed[:, -2:] = np.column_stack([source[origins - 7], second[origins - 7]])
    targets = np.column_stack([
        np.array([load[t:t + 6].mean() for t in origins]),
        np.array([weather[t:t + 6].mean() for t in origins]),
        np.array([occupancy[t:t + 6].mean() for t in origins])])
    return construct_market_data(features, delayed, [7, 8], targets, origins, int(.6 * n), int(.8 * n), cfg)


def empirical_market(csv_path, cfg):
    if cfg["horizon_steps"] != 6:
        raise ValueError("This locked pilot supports only horizon_steps=6.")
    df = pd.read_csv(csv_path)
    dates = pd.to_datetime(df.date)
    n = len(df)
    origins = np.arange(144, n - cfg["horizon_steps"] + 1)
    load = df.Appliances.to_numpy(float)
    lights = df.lights.to_numpy(float)
    T1, T2 = df.T1.to_numpy(float), df.T2.to_numpy(float)
    RH1, RH2 = df.RH_1.to_numpy(float), df.RH_2.to_numpy(float)
    hour = dates.dt.hour.to_numpy() + dates.dt.minute.to_numpy() / 60.
    phase = 2 * np.pi * hour / 24.
    features = np.column_stack([
        np.log1p(load[origins - 1]), np.log1p(load[origins - 6]), np.log1p(load[origins - 144]),
        np.log1p(np.array([load[t - 6:t].mean() for t in origins])),
        np.log1p(np.array([load[t - 24:t].mean() for t in origins])),
        np.log1p(lights[origins - 1]), np.sin(phase[origins]), np.cos(phase[origins]),
        (dates.dt.dayofweek.to_numpy()[origins] >= 5).astype(float),
        T1[origins - 1], T2[origins - 1], RH1[origins - 1], RH2[origins - 1]])
    delayed = features.copy()
    delayed[:, -4:] = np.column_stack([T1[origins - 7], T2[origins - 7], RH1[origins - 7], RH2[origins - 7]])
    energy = np.array([load[t:t + 6].sum() for t in origins])
    targets = np.column_stack([np.log1p(energy),
                              np.array([T1[t:t + 6].mean() for t in origins]),
                              np.log1p(np.array([lights[t:t + 6].sum() for t in origins]))])
    previous_hour = np.array([load[t - 6:t].sum() for t in origins])
    data = construct_market_data(features, delayed, [9, 10, 11, 12], targets, origins,
                                 int(.6 * n), int(.8 * n), cfg, native=energy,
                                 persistence=previous_hour, dates=dates)
    data["metadata"].update(source="UCI Appliances Energy Prediction, dataset 374",
                            measurement_rows=n, target="sum of six future 10-minute appliance-energy readings",
                            physical_units="Wh per next hour", excluded_fields=["T_out", "Press_mm_hg", "RH_out", "Windspeed", "Visibility", "Tdewpoint", "rv1", "rv2"],
                            data_sha256=hashlib.sha256(Path(csv_path).read_bytes()).hexdigest(),
                            publication_archive_available=False)
    return data


def train_steps(net, data, weights, cfg, seed, steps, capture_first=False):
    rng = np.random.default_rng(seed)
    train = data["train"]
    first = None
    for step in range(steps):
        idx = rng.choice(train, size=cfg["batch_size"], replace=True)
        views = rng.choice(4, size=len(idx), p=cfg["path_probabilities"])
        X = data["X"][views, idx]
        net.step(X, data["Y"][idx], weights, cfg["learning_rate"], cfg["weight_decay"])
        if step == 0 and capture_first:
            first = net.copy()
    return net, first


def path_losses(net, data, subset):
    idx = data[subset]
    return np.stack([(net.predict(view[idx])[:, 0] - data["Y"][idx, 0]) ** 2 for view in data["X"]])


def select_arm(losses, cfg, guarded):
    baseline = losses["none"]
    weights = np.array(cfg["path_probabilities"])
    risks = {name: float(weights @ values.mean(1)) for name, values in losses.items()}
    diagnostics = {}
    accepted = ["none"]
    for name, values in losses.items():
        if name == "none":
            diagnostics[name] = {"accepted": True, "upper_difference": [0.] * 4}
            continue
        diff = values - baseline
        upper = []
        for v in diff:
            block_size = cfg["guard_block_size"]
            chunks = [v[i:i + block_size].mean() for i in range(0, len(v), block_size)]
            se = np.std(chunks, ddof=1) / np.sqrt(len(chunks)) if len(chunks) > 1 else 0.
            upper.append(float(v.mean() + cfg["guard_standard_error_multiplier"] * se))
        tolerance = cfg["guard_relative_tolerance"] * baseline.mean(1)
        ok = bool(np.all(np.array(upper) <= tolerance))
        diagnostics[name] = {"accepted": ok, "upper_difference": upper,
                             "mean_difference": diff.mean(1).tolist(), "tolerance": tolerance.tolist()}
        if ok:
            accepted.append(name)
    chosen = min(accepted if guarded else list(losses), key=lambda arm: risks[arm])
    return chosen, diagnostics


def run_market(cfg, seeds, csv_path):
    rows, selections, metadata = [], [], {}
    datasets = ["synthetic"] + (["uci_appliances"] if csv_path else [])
    real_data = empirical_market(csv_path, cfg) if csv_path else None
    for dataset in datasets:
        for seed in seeds:
            start = time.perf_counter()
            data = synthetic_market(seed, cfg) if dataset == "synthetic" else real_data
            metadata[dataset] = data["metadata"]
            net = TinySharedNetwork(data["X"].shape[2], cfg["hidden_units"], 20000 + seed)
            net, _ = train_steps(net, data, ARMS["none"], cfg, 30000 + seed, cfg["warmup_steps"])
            # Fit auxiliary heads on training representations while retaining main predictions exactly.
            tr = data["train"]
            H = np.column_stack([np.tanh(data["X"][0, tr] @ net.W + net.b), np.ones(len(tr))])
            aux_beta = np.linalg.solve(H.T @ H + .1 * np.eye(H.shape[1]), H.T @ data["Y"][tr, 1:])
            net.V[:, 1:] = aux_beta[:-1]
            net.c[1:] = aux_beta[-1]
            checkpoints, one_steps = {}, {}
            for arm, weights in ARMS.items():
                w = weights.copy()
                w[1:] *= cfg["auxiliary_loss_weight"]
                checkpoints[arm], one_steps[arm] = train_steps(net.copy(), data, w, cfg, 40000 + seed,
                                                             cfg["candidate_steps"], True)
            losses = {name: path_losses(model, data, "dev") for name, model in checkpoints.items()}
            short_losses = {name: path_losses(model, data, "dev") for name, model in one_steps.items()}
            mean_arm, _ = select_arm(losses, cfg, False)
            guard_arm, guard_log = select_arm(losses, cfg, True)
            short_arm, short_log = select_arm(short_losses, cfg, True)
            extra_net, _ = train_steps(net.copy(), data, ARMS["none"], cfg, 40000 + seed,
                                       4 * cfg["candidate_steps"])
            methods = {"forecast_only_K": (checkpoints["none"], "none", cfg["candidate_steps"]),
                       "fixed_AB_K": (checkpoints["AB"], "AB", cfg["candidate_steps"]),
                       "mean_path_selector_K": (checkpoints[mean_arm], mean_arm, 4 * cfg["candidate_steps"]),
                       "guarded_path_selector_K": (checkpoints[guard_arm], guard_arm, 4 * cfg["candidate_steps"]),
                       "one_step_guard_then_K": (checkpoints[short_arm], short_arm, 4 + cfg["candidate_steps"]),
                       "forecast_only_4K": (extra_net, "none", 4 * cfg["candidate_steps"])}
            test = data["test"]
            base_losses = path_losses(checkpoints["none"], data, "test").mean(1)
            for method, (model, selected, updates) in methods.items():
                values = path_losses(model, data, "test").mean(1)
                row = {"dataset": dataset, "seed": seed, "method": method, "selected_arm": selected,
                       "weighted_mse": float(np.array(cfg["path_probabilities"]) @ values),
                       "worst_path_mse": float(values.max()),
                       "worst_relative_regression": float(np.max((values - base_losses) / base_losses)),
                       "candidate_gradient_updates": updates,
                       "common_warmup_updates": cfg["warmup_steps"],
                       "parameter_count": sum(getattr(model, k).size for k in ("W", "b", "V", "c"))}
                row.update({path + "_mse": float(value) for path, value in zip(PATHS, values)})
                if data["native"] is not None:
                    mae = []
                    for view in data["X"]:
                        pred = model.predict(view[test])[:, 0] * data["target_scale"][0] + data["target_mean"][0]
                        native_pred = np.maximum(0., np.expm1(np.clip(pred, 0., 20.)))
                        mae.append(np.mean(np.abs(native_pred - data["native"][test])))
                    row["weighted_mae_Wh"] = float(np.array(cfg["path_probabilities"]) @ mae)
                rows.append(row)
            # A simple train-only ridge model sees exactly the same feature views.
            Xridge = np.concatenate([data["X"][p, tr] * np.sqrt(prob) for p, prob in enumerate(cfg["path_probabilities"])])
            Xridge = np.column_stack([Xridge, np.concatenate([np.full(len(tr), np.sqrt(prob)) for prob in cfg["path_probabilities"]])])
            yridge = np.concatenate([data["Y"][tr, 0] * np.sqrt(prob) for prob in cfg["path_probabilities"]])
            beta = np.linalg.solve(Xridge.T @ Xridge + np.eye(Xridge.shape[1]), Xridge.T @ yridge)
            pred_ridge = np.stack([np.column_stack([view[test], np.ones(len(test))]) @ beta for view in data["X"]])
            rv = ((pred_ridge - data["Y"][test, 0]) ** 2).mean(1)
            rrow = {"dataset": dataset, "seed": seed, "method": "ridge", "selected_arm": "not_applicable",
                    "weighted_mse": float(np.array(cfg["path_probabilities"]) @ rv), "worst_path_mse": float(rv.max()),
                    "worst_relative_regression": float(np.max((rv - base_losses) / base_losses)),
                    "candidate_gradient_updates": 0, "common_warmup_updates": 0, "parameter_count": len(beta)}
            rrow.update({path + "_mse": float(value) for path, value in zip(PATHS, rv)})
            if data["native"] is not None:
                rp = np.maximum(0, np.expm1(np.clip(pred_ridge * data["target_scale"][0] + data["target_mean"][0], 0, 20)))
                rrow["weighted_mae_Wh"] = float(np.array(cfg["path_probabilities"]) @ np.abs(rp - data["native"][test]).mean(1))
                persist = (np.log1p(data["persistence"][test]) - data["target_mean"][0]) / data["target_scale"][0]
                pv = float(np.mean((persist - data["Y"][test, 0]) ** 2))
                prow = {"dataset": dataset, "seed": seed, "method": "previous_hour_persistence", "selected_arm": "not_applicable",
                        "weighted_mse": pv, "worst_path_mse": pv,
                        "worst_relative_regression": float(np.max((pv - base_losses) / base_losses)),
                        "candidate_gradient_updates": 0, "common_warmup_updates": 0, "parameter_count": 0,
                        "weighted_mae_Wh": float(np.abs(data["persistence"][test] - data["native"][test]).mean())}
                prow.update({path + "_mse": pv for path in PATHS})
                rows.append(prow)
            rows.append(rrow)
            selections.append({"dataset": dataset, "seed": seed, "mean_arm": mean_arm,
                               "guarded_arm": guard_arm, "one_step_arm": short_arm,
                               "guard": guard_log, "one_step_guard": short_log,
                               "elapsed_seconds_all_methods": time.perf_counter() - start})
            print(f"market {dataset} seed={seed} complete", flush=True)
    metrics = ["weighted_mse", "worst_path_mse", "worst_relative_regression"] + [p + "_mse" for p in PATHS]
    return {"rows": rows, "aggregate": summarize(rows, ["dataset", "method"], metrics),
            "paired": paired_summary(rows, ["dataset"], "forecast_only_K", metrics),
            "selections": selections, "metadata": metadata}


def kl_project(prior, release, raw_children, tolerance=1e-11, max_iterations=10000):
    """I-projection of strictly positive Q onto prescribed row/column marginals."""
    if not np.isfinite(tolerance) or tolerance <= 0 or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("positive finite tolerance and positive integer max_iterations required")
    prior = np.asarray(prior, float).copy()
    release = np.asarray(release, float).copy()
    raw_children = np.asarray(raw_children, float)
    if prior.ndim != 1 or release.ndim != 1 or raw_children.shape != (len(release), len(prior)):
        raise ValueError("invalid marginal/table dimensions")
    if np.any(prior <= 0) or np.any(release <= 0) or np.any(raw_children <= 0):
        raise ValueError("strictly positive support required; smoothing is part of the fitted model")
    if not np.isclose(prior.sum(), 1, rtol=1e-10, atol=1e-10) or not np.isclose(release.sum(), 1, rtol=1e-10, atol=1e-10) or not np.allclose(raw_children.sum(1), 1, rtol=1e-10, atol=1e-10):
        raise ValueError("marginals and children must be normalized")
    # Remove floating-point mass drift before inheriting a projected child.
    # Otherwise two successive tables can prescribe different total masses.
    prior /= prior.sum()
    release /= release.sum()
    joint = release[:, None] * raw_children
    for iteration in range(max_iterations):
        joint *= (release / joint.sum(1))[:, None]
        joint *= (prior / joint.sum(0))[None, :]
        joint *= (release / joint.sum(1))[:, None]
        error = max(np.max(np.abs(joint.sum(1) - release)), np.max(np.abs(joint.sum(0) - prior)))
        if error <= tolerance:
            children = normalize_rows(joint)
            error = max(error, float(np.max(np.abs(release @ children - prior))))
            if error <= tolerance:
                return children, float(error), iteration + 1
    raise RuntimeError(f"KL projection failed to converge: marginal error={error}")


class ReleaseLedger:
    """One target/version, one inherited prior, unique immutable event identities."""
    def __init__(self, prior, target_id, model_version):
        self.prior = np.asarray(prior, float).copy()
        self.target_id = target_id
        self.model_version = model_version
        self.seen = {}

    def update(self, event_id, event_index, release_probabilities, raw_children, target_id, model_version,
               event_payload_digest=None):
        if target_id != self.target_id or model_version != self.model_version:
            raise ValueError("target or model-version changes require a new ledger")
        if not isinstance(event_index, (int, np.integer)) or not 0 <= event_index < len(release_probabilities):
            raise ValueError("event index outside the declared mutually exclusive event partition")
        immutable_identity = (int(event_index), event_payload_digest)
        if event_id in self.seen:
            if self.seen[event_id] != immutable_identity:
                raise ValueError("same event identity has conflicting category or payload; use a new revision identity")
            return self.prior.copy()
        children, _, _ = kl_project(self.prior, release_probabilities, raw_children)
        self.prior = children[event_index].copy()
        self.seen[event_id] = immutable_identity
        return self.prior.copy()


def score_probabilities(probs, y):
    probs = np.asarray(probs)
    y = np.asarray(y, int)
    true = np.eye(probs.shape[1])[y]
    return {"log_score": float(-np.log(probs[np.arange(len(y)), y]).mean()),
            "brier": float(np.square(probs - true).sum(1).mean()),
            "ordered_crps": float(np.square(np.cumsum(probs, axis=1)[:, :-1] - np.cumsum(true, axis=1)[:, :-1]).sum(1).mean())}


def signal_truth(cfg):
    G, B, E = cfg["contexts"], cfg["target_bins"], cfg["release_events"]
    y = np.arange(B)
    means = np.linspace(1.3, B - 2.3, G) + .5 * np.sin(np.arange(G))
    priors = softmax(-.5 * ((y[None, :] - means[:, None]) / 1.45) ** 2, axis=1)
    event_laws = []
    for stage in range(2):
        law = np.empty((G, B, E))
        for g in range(G):
            p_none = .13 + .12 * (y / (B - 1)) + .03 * np.cos(g + stage)
            centers = np.array([.5, (B - 1) / 2, B - 1.5]) + .2 * np.sin(g)
            present = softmax(-.5 * ((y[:, None] - centers[None, :]) / (1.3 + .25 * stage)) ** 2, axis=1)
            law[g, :, 0] = p_none
            law[g, :, 1:] = (1 - p_none[:, None]) * present
        event_laws.append(law)
    return priors, event_laws


def synthetic_signal(seed, cfg):
    rng = np.random.default_rng(50000 + seed)
    n = cfg["train_episodes"] + cfg["development_episodes"] + cfg["test_episodes"]
    priors, laws = signal_truth(cfg)
    g = rng.integers(cfg["contexts"], size=n)
    y = np.array([rng.choice(cfg["target_bins"], p=priors[context]) for context in g])
    events = [np.array([rng.choice(cfg["release_events"], p=law[context, target]) for context, target in zip(g, y)]) for law in laws]
    return g, y, events[0], events[1]


def fit_signal(data, cfg):
    g, y, e1, e2 = data
    G, B, E = cfg["contexts"], cfg["target_bins"], cfg["release_events"]
    ntr, ndv = cfg["train_episodes"], cfg["development_episodes"]
    train = np.arange(ntr)
    dev = np.arange(ntr, ntr + ndv)
    cy = np.zeros((G, B))
    cr1 = np.zeros((G, E))
    cq1 = np.zeros((G, E, B))
    cr2 = np.zeros((G, E, E))
    cq2 = np.zeros((G, E, E, B))
    np.add.at(cy, (g[train], y[train]), 1)
    np.add.at(cr1, (g[train], e1[train]), 1)
    np.add.at(cq1, (g[train], e1[train], y[train]), 1)
    np.add.at(cr2, (g[train], e1[train], e2[train]), 1)
    np.add.at(cq2, (g[train], e1[train], e2[train], y[train]), 1)
    settings = {}
    arrays = {}
    specs = [("p0", cy, (g[dev],), y[dev]),
             ("rho1", cr1, (g[dev],), e1[dev]),
             ("q1", cq1, (g[dev], e1[dev]), y[dev]),
             ("rho2", cr2, (g[dev], e1[dev]), e2[dev]),
             ("q2", cq2, (g[dev], e1[dev], e2[dev]), y[dev])]
    for name, counts, ix, truth in specs:
        candidates = {alpha: normalize_rows(counts + alpha) for alpha in cfg["smoothing_candidates"]}
        alpha = min(candidates, key=lambda a: score_probabilities(candidates[a][ix], truth)["log_score"])
        settings[name + "_smoothing"] = alpha
        arrays[name] = candidates[alpha]
    joint_candidates = {}
    for alpha in cfg["joint_smoothing_candidates"]:
        joint = cq2 + alpha
        joint /= joint.sum((1, 2, 3), keepdims=True)
        joint_candidates[alpha] = joint
    alpha = min(joint_candidates, key=lambda a: score_probabilities(normalize_rows(joint_candidates[a])[g[dev], e1[dev], e2[dev]], y[dev])["log_score"])
    arrays["joint"] = joint_candidates[alpha]
    settings["joint_smoothing"] = alpha
    return arrays, settings


def run_signal(cfg, seeds):
    rows, settings_all, constraint_log = [], [], []
    for seed in seeds:
        start = time.perf_counter()
        data = synthetic_signal(seed, cfg)
        arrays, settings = fit_signal(data, cfg)
        g, y, e1, e2 = data
        offset = cfg["train_episodes"] + cfg["development_episodes"]
        g, y, e1, e2 = [v[offset:] for v in (g, y, e1, e2)]
        p0, rho1, q1, rho2, q2 = [arrays[k].copy() for k in ("p0", "rho1", "q1", "rho2", "q2")]
        raw_final = q2[g, e1, e2]
        raw_stage1 = q1[g, e1]
        for scenario in ("matched", "biased_prior", "biased_release_law"):
            anchor = p0.copy()
            r1, r2 = rho1.copy(), rho2.copy()
            if scenario == "biased_prior":
                wrong = np.full(cfg["target_bins"], .05 / (cfg["target_bins"] - 1))
                wrong[0] = .95
                weight = cfg["bad_prior_mixing_weight"]
                anchor = (1 - weight) * anchor + weight * wrong
            if scenario == "biased_release_law":
                weight = cfg["bad_release_law_mixing_weight"]
                r1 = (1 - weight) * r1 + weight * r1[:, ::-1]
                r2 = (1 - weight) * r2 + weight * r2[:, :, ::-1]
            projected1 = np.empty_like(q1)
            projected2 = np.empty_like(q2)
            errors, iterations, raw_errors = [], [], []
            for context in range(cfg["contexts"]):
                projected1[context], err, it = kl_project(anchor[context], r1[context], q1[context], cfg["projection_tolerance"], cfg["projection_max_iterations"])
                errors.append(err)
                iterations.append(it)
                raw_errors.append(float(np.max(np.abs(r1[context] @ q1[context] - anchor[context]))))
                for event in range(cfg["release_events"]):
                    projected2[context, event], err, it = kl_project(projected1[context, event], r2[context, event], q2[context, event], cfg["projection_tolerance"], cfg["projection_max_iterations"])
                    errors.append(err)
                    iterations.append(it)
                    raw_errors.append(float(np.max(np.abs(r2[context, event] @ q2[context, event] - q1[context, event]))))
            for method, final, first in [("raw_independent_heads", raw_final, raw_stage1),
                                          ("projected_heads", projected2[g, e1, e2], projected1[g, e1])]:
                metrics = score_probabilities(final, y)
                row = {"dataset": "synthetic_release_episodes", "seed": seed, "scenario": scenario,
                       "method": method, **metrics,
                       "stage1_log_score": score_probabilities(first, y)["log_score"],
                       "prior_log_score": score_probabilities(anchor[g], y)["log_score"],
                       "maximum_marginal_error": max(errors) if method == "projected_heads" else max(raw_errors)}
                rows.append(row)
            if scenario == "matched":
                joint = arrays["joint"]
                j0 = joint.sum((1, 2))
                j1 = normalize_rows(joint.sum(2))
                j2 = normalize_rows(joint)
                jrho1 = joint.sum((2, 3))
                jrho2 = normalize_rows(joint.sum(3))
                jerr1 = np.max(np.abs(np.einsum("ge,geb->gb", jrho1, j1) - j0))
                jerr2 = np.max(np.abs(np.einsum("gej,gejb->geb", jrho2, j2) - j1))
                rows.append({"dataset": "synthetic_release_episodes", "seed": seed, "scenario": scenario,
                             "method": "coherent_joint_histogram", **score_probabilities(j2[g, e1, e2], y),
                             "stage1_log_score": score_probabilities(j1[g, e1], y)["log_score"],
                             "prior_log_score": score_probabilities(j0[g], y)["log_score"],
                             "maximum_marginal_error": float(max(jerr1, jerr2))})
            constraint_log.append({"seed": seed, "scenario": scenario, "max_marginal_error": max(errors),
                                   "max_ipf_iterations": max(iterations), "max_raw_coherence_error": max(raw_errors)})
        settings_all.append({"seed": seed, **settings, "elapsed_seconds": time.perf_counter() - start})
        print(f"signal seed={seed} complete", flush=True)
    metrics = ["log_score", "brier", "ordered_crps", "stage1_log_score", "prior_log_score", "maximum_marginal_error"]
    return {"rows": rows, "aggregate": summarize(rows, ["scenario", "method"], metrics),
            "paired": paired_summary(rows, ["scenario"], "raw_independent_heads", metrics),
            "settings": settings_all, "constraints": constraint_log,
            "data_scope": "Synthetic time-ordered independent episodes with two informative release opportunities; no measured publication archive.",
            "timing_assumption": "Training targets are mature before development. Episodes are independent and indexed by decision time; no real publication timestamp claim.",
            "event_names": ["not_arrived_by_deadline", "low_release", "middle_release", "high_release"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--only", choices=["all", "market", "signal"], default="all")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = {"protocol_version": config["protocol_version"],
               "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
               "interpretation": "Initial CPU pilot, not full project or published-baseline replication.",
               "seed_interval_interpretation": "Descriptive normal-approximation interval: mean difference +/- 1.96 sample-SD/sqrt(n). No asserted confidence coverage, temporal independence or household-population claim.",
               "compute_interpretation": "candidate_gradient_updates is an algorithmic update budget, not measured independent method runtime or equal FLOPs. Checkpoints are shared across selectors; elapsed time is measured for the complete seed experiment."}
    if args.only in ("all", "market"):
        results["market"] = run_market(config["market"], config["seeds"], args.data)
    if args.only in ("all", "signal"):
        results["signal"] = run_signal(config["signal"], config["seeds"])
    results["elapsed_seconds"] = time.perf_counter() - started
    dump(args.output / "results.json", results)
    for project in ("market", "signal"):
        if project in results:
            for kind in ("rows", "aggregate", "paired"):
                pd.DataFrame(results[project][kind]).to_csv(args.output / f"{project}_{kind}.csv", index=False)
    print(f"Complete: {args.output / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
