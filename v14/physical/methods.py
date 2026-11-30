"""Pre-audit, observable-routed Gray4/Gray7 complexity paths.

Historical learners and audit equations are imported unchanged. Simulator labels
are used only while fitting the development hierarchy, never by the runtime
router or the audit decision.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "physical_v14_frozen_v12", ROOT / "baseline/v12/physical/core.py")
baseline = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = baseline
_spec.loader.exec_module(baseline)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def digest(value):
    return hashlib.sha256(json.dumps(jsonable(value), sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()


def observed_features(bank, fitted_gray7):
    """All features exist before the independent audit is requested."""
    return np.array([np.mean(bank.temperature), fitted_gray7.coefficients[0],
                     fitted_gray7.coefficients[3]], dtype=float)


def complexity_path(gray4, gray7, gray7_weight, box):
    w = float(gray7_weight)
    if not np.isfinite(w) or not 0 <= w <= 1:
        raise ValueError("A convex Gray7 weight in [0, 1] is required")
    if w == 1.:
        return gray7
    if w == 0.:
        return gray4
    model = baseline.v5.mix_models(gray4, [gray7], [w], box)
    if not model.constrained or model.min_slack < -1e-8:
        raise AssertionError("The convex path violated a physical constraint")
    return model


def singleton_path_plan(original_plan, path_predictions, name):
    """Preserve v12 counts; audit may choose only one segment's lambda."""
    p = np.asarray(path_predictions, float)
    if p.shape != original_plan.reference.shape or not np.isfinite(p).all():
        raise ValueError("A finite pre-audit path prediction is required")
    d = (p - original_plan.reference)[:, None]
    a = original_plan.weights[:, None] * d / np.sqrt(original_plan.counts[:, None])
    return replace(original_plan, directions=baseline.immutable(d), names=(name,),
                   critical=float(t.ppf(1 - original_plan.alpha, original_plan.df)),
                   covariance_unit=baseline.immutable(a.T @ a), numerical_alpha=0.,
                   quantile_draws=0, order_index=0, numerical_failure_bound=0.)


def optimal_weight(records):
    if not records:
        raise ValueError("Development records are required")
    a = np.concatenate([r["gray4_prediction"] for r in records])
    b = np.concatenate([r["gray7_prediction"] for r in records])
    y = np.concatenate([r["validation_response"] for r in records])
    def objective(w):
        return float(np.mean(np.abs(a + w * (b - a) - y)))
    result = minimize_scalar(objective, bounds=(0., 1.), method="bounded",
                             options={"xatol": 1e-8, "maxiter": 100})
    options = [(objective(1.), 1.), (objective(0.), 0.), (result.fun, float(result.x))]
    best = min(options, key=lambda x: (round(x[0], 12), -x[1]))
    return best[1]


def _hierarchy(records, strata):
    global_w = optimal_weight(records)
    mechanisms = sorted({r["mechanism"] for r in records})
    cells = sorted({r["cell"] for r in records})
    mechanism_w = {k: optimal_weight([r for r in records if r["mechanism"] == k])
                   for k in mechanisms}
    cell_w = {k: optimal_weight([r for r in records if r["cell"] == k]) for k in cells}
    local, pooled, hard = {}, {}, {}
    for key in strata:
        mechanism, cell = key.split("|")
        subset = [r for r in records if r["mechanism"] == mechanism and r["cell"] == cell]
        local[key] = optimal_weight(subset)
        prior = (global_w + mechanism_w[mechanism] + cell_w[cell]) / 3
        pooled[key] = .5 * local[key] + .5 * prior
        errors = np.mean([[np.mean(np.abs(np.asarray(r["family_predictions"])[k] -
                                                r["validation_response"]))
                           for k in range(4)] for r in subset], axis=0)
        # Prefer the strong full-target Gray7 baseline on numerical ties.
        hard[key] = min([1, 0, 2, 3], key=lambda k: (round(float(errors[k]), 12), [1, 0, 2, 3].index(k)))
    return dict(global_weight=global_w, mechanism_weights=mechanism_w,
                shift_weights=cell_w, local_weights=local, hierarchical_weights=pooled,
                hard_choices=hard)


def fit_registry(records, settings):
    """Fit hierarchy/router only from development-seed records."""
    seeds = sorted({int(r["seed"]) for r in records})
    if set(seeds) != set(settings["development_seeds"]):
        raise ValueError("Exactly the registered development seeds are required")
    registry = dict(schema=1, source="development_only", final_results_seen=False,
                    development_seeds=seeds, settings=settings, contracts={})
    for contract in ("iid", "corr"):
        group = [r for r in records if r["contract"] == contract]
        strata = sorted({r["mechanism"] + "|" + r["cell"] for r in group})
        fitted = _hierarchy(group, strata)
        loo = {s: _hierarchy([r for r in group if r["seed"] != s], strata) for s in seeds}
        ranges, safe, stable_hard = {}, {}, {}
        for key in strata:
            values = [loo[s]["hierarchical_weights"][key] for s in seeds]
            ranges[key] = float(np.ptp(values))
            safe[key] = (fitted["hierarchical_weights"][key]
                         if ranges[key] <= settings["stability_range"] and
                         len(seeds) >= settings["minimum_development_seeds"] else 1.)
            chosen = fitted["hard_choices"][key]
            agreement = sum(loo[s]["hard_choices"][key] == chosen for s in seeds)
            stable_hard[key] = chosen if agreement >= settings["hard_stability_votes"] else 1
        features = np.asarray([r["observed_features"] for r in group])
        center, scale = features.mean(axis=0), features.std(axis=0)
        scale = np.maximum(scale, np.array([1., .001, .0001]))
        centroids = []
        for key in strata:
            subset = [r["observed_features"] for r in group
                      if r["mechanism"] + "|" + r["cell"] == key]
            centroids.append((np.mean(subset, axis=0) - center) / scale)
        registry["contracts"][contract] = fitted | dict(
            strata=strata, safe_weights=safe, stable_hard_choices=stable_hard,
            leave_one_seed_weight_ranges=ranges,
            leave_one_seed_weights={str(s): loo[s]["hierarchical_weights"] for s in seeds},
            feature_center=center, feature_scale=scale, feature_centroids=centroids,
            feature_names=["observed_mean_temperature", "fitted_discharge_coefficient",
                           "fitted_order_coefficient"])
    return jsonable(registry)


def route(registry, contract, features, variant):
    """Observable-only API: no truth, scenario, noise, or audit response input."""
    if variant not in ("hierarchical", "safe", "cellwise_observed", "stability"):
        raise ValueError(variant)
    group = registry["contracts"][contract]
    x = np.asarray(features, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        return dict(weight=1., choice=1, fallback=True, nearest_distance=None, probabilities=[])
    z = (x - np.asarray(group["feature_center"])) / np.asarray(group["feature_scale"])
    distances = np.sqrt(np.sum((np.asarray(group["feature_centroids"]) - z) ** 2, axis=1))
    nearest = int(np.argmin(distances))
    if distances[nearest] > registry["settings"]["support_radius"]:
        return dict(weight=1., choice=1, fallback=True, nearest_distance=float(distances[nearest]), probabilities=[])
    logits = -.5 * distances ** 2
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    key = group["strata"][nearest]
    if variant == "safe":
        unstable = (group["leave_one_seed_weight_ranges"][key] > registry["settings"]["stability_range"] or
                    len(registry["development_seeds"]) < registry["settings"]["minimum_development_seeds"])
        if unstable:
            return dict(weight=1., choice=1, fallback=True, nearest_distance=float(distances[nearest]),
                        probabilities=probabilities.tolist())
    if variant in ("cellwise_observed", "stability"):
        choices = group["hard_choices"] if variant == "cellwise_observed" else group["stable_hard_choices"]
        return dict(weight=None, choice=int(choices[key]), fallback=int(choices[key]) == 1,
                    nearest_distance=float(distances[nearest]), probabilities=probabilities.tolist())
    weights = group["hierarchical_weights"] if variant == "hierarchical" else group["safe_weights"]
    w = float(probabilities @ np.asarray([weights[k] for k in group["strata"]]))
    return dict(weight=w, choice=None, fallback=abs(w - 1.) < 1e-12,
                nearest_distance=float(distances[nearest]), probabilities=probabilities.tolist())
