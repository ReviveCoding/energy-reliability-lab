"""Observable cost-sensitive convex-path routing for PhysicalTwin-Audit v15.

The historical learner/audit primitives are loaded unchanged. Only observable
features, offline development losses and seed identifiers train the new router.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import sys
sys.dont_write_bytecode = True
import importlib.util
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("physical_v14_methods_for_v15", ROOT / "v14/physical/methods.py")
legacy = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = legacy
_spec.loader.exec_module(legacy)
baseline = legacy.baseline
jsonable, digest = legacy.jsonable, legacy.digest
observed_features = legacy.observed_features
complexity_path = legacy.complexity_path
singleton_path_plan = legacy.singleton_path_plan

VARIANTS = {"safe_depth1": (1, True), "safe_depth2": (2, True), "point_depth2": (2, False)}


def _leaf(losses, seeds, indices, settings, guarded, name):
    weights = settings["weights"]
    reference = losses[indices, -1]
    identities = sorted(set(int(x) for x in seeds[indices]))
    scores = []
    for k, weight in enumerate(weights):
        differences = losses[indices, k] - reference
        seed_mean = np.array([differences[seeds[indices] == seed].mean() for seed in identities])
        n = len(seed_mean)
        se = float(seed_mean.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        upper = float(seed_mean.mean() + t.ppf(1-settings["leaf_alpha"], n-1) * se) if n > 1 else None
        wins = int(np.sum(seed_mean < -1e-12))
        eligible = weight == 1. or not guarded or (n >= settings["minimum_leaf_seeds"] and
                    wins / n >= settings["minimum_leaf_win_fraction"] and upper is not None and upper < 0.)
        scores.append(dict(weight=weight, index=k, mean_loss=float(losses[indices, k].mean()),
                           paired_difference=float(seed_mean.mean()), paired_upper=upper,
                           wins=wins, seeds=n, eligible=bool(eligible)))
    chosen = min((row for row in scores if row["eligible"]),
                 key=lambda row: (round(row["mean_loss"], 12), -row["weight"]))
    return dict(kind="leaf", leaf_id=name, weight=chosen["weight"], weight_index=chosen["index"],
                records=len(indices), training_seeds=identities, evidence=scores,
                routed_loss_sum=float(losses[indices, chosen["index"]].sum()))


def _tree(features, losses, seeds, indices, settings, depth, guarded, name="root"):
    leaf = _leaf(losses, seeds, indices, settings, guarded, name)
    if depth == 0:
        return leaf
    best = None
    for feature in range(features.shape[1]):
        thresholds = np.unique(np.quantile(features[indices, feature], settings["split_quantiles"]))
        for threshold in thresholds:
            left = indices[features[indices, feature] <= threshold]
            right = indices[features[indices, feature] > threshold]
            if any(len(child) < settings["minimum_leaf_records"] or
                   len(set(seeds[child])) < settings["minimum_leaf_seeds"] for child in (left, right)):
                continue
            lo = _leaf(losses, seeds, left, settings, guarded, name + "L")
            hi = _leaf(losses, seeds, right, settings, guarded, name + "R")
            score = lo["routed_loss_sum"] + hi["routed_loss_sum"]
            key = (round(score, 12), feature, float(threshold))
            if best is None or key < best[0]:
                best = (key, left, right, float(threshold), feature)
    if best is None or leaf["routed_loss_sum"] - best[0][0] <= settings["minimum_split_gain"]:
        return leaf
    _, left, right, threshold, feature = best
    return dict(kind="split", feature=feature, threshold=threshold,
                parent_leaf=leaf, gain=leaf["routed_loss_sum"]-best[0][0],
                left=_tree(features, losses, seeds, left, settings, depth-1, guarded, name + "L"),
                right=_tree(features, losses, seeds, right, settings, depth-1, guarded, name + "R"))


def leaf_for(tree, features):
    while tree["kind"] == "split":
        tree = tree["left"] if features[tree["feature"]] <= tree["threshold"] else tree["right"]
    return tree


def fit_router(features, losses, seeds, settings, variant):
    """Fit the actual observable partition; no latent metadata is accepted."""
    x, y, s = np.asarray(features, float), np.asarray(losses, float), np.asarray(seeds, int)
    if x.ndim != 2 or x.shape[1] != 3 or y.shape != (len(x), len(settings["weights"])) or s.shape != (len(x),):
        raise ValueError("Invalid observable training table")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite observable training data")
    distinct = sorted(set(int(v) for v in s))
    if distinct != sorted(settings["development_seeds"]):
        raise ValueError("Exactly the registered development seeds are required")
    depth, guarded = VARIANTS[variant]
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), np.array([1., .001, .0001]))
    tree = _tree(x, y, s, np.arange(len(x)), settings, depth, guarded)
    leave_one_out = {str(seed): _tree(x, y, s, np.flatnonzero(s != seed), settings, depth, guarded)
                     for seed in distinct} if guarded else {}
    model = dict(variant=variant, guarded=guarded, depth=depth, tree=tree,
                 leave_one_seed_trees=leave_one_out, development_seeds=distinct,
                 feature_names=["observed_mean_temperature", "fitted_discharge_coefficient", "fitted_order_coefficient"],
                 feature_center=center, feature_scale=scale, support_features=(x-center)/scale,
                 settings=settings, training_loss_digest=digest(y), training_feature_digest=digest(x),
                 training_seed_digest=digest(s), final_results_seen=False)
    return jsonable(model)


def route(model, features):
    """A fixed observable rule returns one candidate before audit responses."""
    x = np.asarray(features, float)
    if x.shape != (3,) or not np.isfinite(x).all():
        return dict(weight=1., choice=1, fallback=True, reason="invalid_features", distance=None,
                    leaf_id=None, leave_one_seed_weights=[], stable_votes=0, weight_span=None)
    standardized = (x-np.asarray(model["feature_center"]))/np.asarray(model["feature_scale"])
    distance = float(np.linalg.norm(np.asarray(model["support_features"])-standardized, axis=1).min())
    if distance > model["settings"]["support_radius"]:
        return dict(weight=1., choice=1, fallback=True, reason="outside_development_support", distance=distance,
                    leaf_id=None, leave_one_seed_weights=[], stable_votes=0, weight_span=None)
    leaf = leaf_for(model["tree"], x)
    weight = float(leaf["weight"])
    folds = [float(leaf_for(tree, x)["weight"]) for tree in model["leave_one_seed_trees"].values()]
    votes = sum(w < 1. for w in folds)
    span = float(np.ptp([weight] + folds)) if folds else 0.
    reason = "supported_shrinkage" if weight < 1. else "gray7_leaf"
    if model["guarded"] and weight < 1. and (
        votes < np.ceil(model["settings"]["stability_vote_fraction"] * len(folds)) or
        span > model["settings"]["stability_range"]):
        weight, reason = 1., "leave_one_seed_instability"
    return dict(weight=weight, choice=1 if weight == 1. else None, fallback=weight == 1., reason=reason,
                distance=distance, leaf_id=leaf["leaf_id"], leave_one_seed_weights=folds,
                stable_votes=votes, weight_span=span)


def fit_registry(features, losses, seeds, settings):
    """Each mapping is keyed only by the known audit contract, not strata."""
    return dict(schema=15, source="v15_development_observable_audited_losses_only", final_results_seen=False,
                settings=settings, contracts={contract: {variant: fit_router(features[contract], losses[contract],
                    seeds[contract], settings, variant) for variant in VARIANTS} for contract in ("iid", "corr")})
