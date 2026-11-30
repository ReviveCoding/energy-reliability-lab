"""Representation and public multi-step geometry experiment.

The unchanged reference_v1.py is copied from the original experiment. Every
write is confined to this v2 directory. Only synthetic data are used. Public
seeds and common random numbers are a reproducibility device, not a deployment
privacy guarantee. No raw-private global weights or geometry adaptation occur.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import reference_v1 as ref

STATES = ref.STATES
GEOMETRY_METHODS = (
    "identity", "small_radius", "one_step_isotropic", "one_step_diagonal",
    "rollout_isotropic", "rollout_diagonal",
)


def rng(seed: int, tag: int, config: dict) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([config["rng_namespace"], seed, tag]))


def make_data(seed: int, tag: int, n: int, name: str, config: dict,
              scenario: str = "matched", private_population: bool = False) -> ref.Households:
    return ref.generate_households(
        rng(seed, tag, config), n, config["windows_per_household"], config["horizon"],
        f"v2_seed{seed}_{name}", scenario, private_population,
    )


def represent(raw: ref.Households, representation: str) -> ref.Households:
    if representation not in ("shared_slope", "state_interaction"):
        raise ValueError("unknown representation")
    x = raw.x.copy()
    if representation == "state_interaction":
        interaction = x[..., 5] * x[..., 6]
        x = np.concatenate([x, interaction[..., None]], axis=-1)
    return ref.Households(raw.ids.copy(), x, raw.y.copy())


def apply_transform(raw: ref.Households, representation: str, transform: dict) -> ref.Households:
    data = represent(raw, representation)
    data.x = (data.x - np.asarray(transform["feature_mean"])) / np.asarray(transform["feature_sd"])
    data.y = (data.y - transform["target_mean"]) / transform["target_sd"]
    return data


def prediction_statistics(data: ref.Households) -> tuple[np.ndarray, np.ndarray, float]:
    x = data.x.reshape(len(STATES), -1, data.x.shape[-1])
    y = data.y.reshape(-1)
    return (np.einsum("sni,snj->sij", x, x) / len(y),
            np.einsum("sni,n->si", x, y) / len(y), float(np.mean(y * y)))


def state_mse(weights: np.ndarray, statistics: tuple) -> np.ndarray:
    gram, cross, y2 = statistics
    return np.einsum("...i,sij,...j->...s", weights, gram, weights) - 2 * np.einsum(
        "...i,si->...s", weights, cross) + y2


def fit_public_statewise_reference(datasets: list[ref.Households]) -> np.ndarray:
    """A common reference for BOTH representations, using only original features.

    Each state has a separate public linear fit. This is a feasible public
    benchmark, not an estimate assumed to equal the private Bayes risk.
    """
    grams, crosses, counts = [], [], []
    for data in datasets:
        original_features = ref.Households(data.ids, data.x[..., :10], data.y)
        gram, cross, _ = prediction_statistics(original_features)
        grams.append(gram)
        crosses.append(cross)
        counts.append(len(data.ids))
    gram = np.average(np.stack(grams), axis=0, weights=counts)
    cross = np.average(np.stack(crosses), axis=0, weights=counts)
    penalty = .001 * np.eye(10)
    penalty[0, 0] = 0
    return np.stack([np.linalg.solve(gram[s] + penalty, cross[s]) for s in range(len(STATES))])


def reference_household_mse(weights: np.ndarray, test: ref.Households) -> np.ndarray:
    predictions = np.einsum("shwtd,sd->shwt", test.x[..., :10], weights)
    return ((predictions - test.y[None, ...]) ** 2).mean(axis=(2, 3))


def draws(seed: int, tag: int, n: int, p: int, config: dict) -> tuple[np.ndarray, np.ndarray]:
    pc = config["private_mechanism"]
    random = rng(seed, tag, config)
    masks = random.random((pc["steps"], n)) < pc["poisson_probability"]
    # The first ten noise coordinates match across representations.
    normal = random.normal(size=(pc["steps"], config["max_parameter_dimension"]))[:, :p]
    return masks, normal


def train_many(hh: np.ndarray, b: np.ndarray, start: np.ndarray, diagonals: np.ndarray,
               masks: np.ndarray, gaussian: np.ndarray, config: dict) -> tuple[np.ndarray, dict]:
    """Vectorized independent candidate trajectories, sharing synthetic draws.

    This is algebraically the unchanged whole-household reference mechanism.
    Candidates interact only through the public/synthetic random numbers.
    """
    pc = config["private_mechanism"]
    diagonals = np.atleast_2d(diagonals)
    if np.any(diagonals <= 0) or diagonals.shape[1] != len(start):
        raise ValueError("positive diagonals of the correct dimension required")
    ws = np.broadcast_to(start, diagonals.shape).copy()
    square_root = np.sqrt(diagonals)
    count = 0
    clipped_count = np.zeros(len(ws), dtype=np.int64)
    for selected, noise in zip(masks, gaussian):
        hs, bs = hh[selected], b[selected]
        # Reshape to a matrix multiply to keep all candidate runs on one BLAS thread.
        gradients = (hs.reshape(-1, len(start)) @ ws.T).reshape(
            len(hs), len(start), len(ws)).transpose(2, 0, 1) - bs[None, ...]
        norms = np.linalg.norm(gradients / square_root[:, None, :], axis=-1)
        scales = np.minimum(1.0, pc["clip_C"] / np.maximum(norms, np.finfo(float).tiny))
        clipped = (gradients * scales[..., None]).sum(axis=1)
        ws -= pc["learning_rate"] / pc["fixed_public_normalizer"] * (
            clipped + pc["noise_multiplier"] * pc["clip_C"] * square_root * noise[None, :])
        count += len(hs)
        clipped_count += np.sum(scales < 1.0, axis=1)
    return ws, {"selected_household_contributions": count,
                "clipping_rate": clipped_count / max(count, 1)}


def candidate_pools(seed: int, p: int, config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-count candidate pools with identical scalar-scale coverage.

    The diagonal family is not a superset of the isotropic family. Its advantage
    on selection data is therefore not forced by candidate-set inclusion.
    """
    rc = config["rollout_selection"]
    low, high = config["geometry"]["diagonal_eigenvalue_bounds"]
    n = rc["candidates_per_family"]
    if n < 3:
        raise ValueError("at least three public candidates required")
    scales = np.geomspace(low, high, n)
    identity_index = int(np.argmin(np.abs(np.log(scales))))
    scales[identity_index] = 1.0
    isotropic = np.broadcast_to(scales[:, None], (n, p)).copy()
    shape = rng(seed, 30, config).normal(size=(n, config["max_parameter_dimension"]))[:, :p]
    shape -= shape.mean(axis=1, keepdims=True)
    shape *= rc["diagonal_log_shape_sd"]
    diagonal = []
    for i, (scale, direction) in enumerate(zip(scales, shape)):
        amount = 1.0
        if direction.max() > 0:
            amount = min(amount, np.log(high / scale) / direction.max())
        if direction.min() < 0:
            amount = min(amount, np.log(scale / low) / (-direction.min()))
        if i == identity_index:
            amount = 0.0
        diagonal.append(scale * np.exp(max(amount, 0.0) * direction))
    diagonal = np.clip(np.array(diagonal), low, high)
    return isotropic, diagonal, scales


def choose_public_geometries(seed: int, public_fit: ref.Households,
                             public_train: ref.Households, public_validation: ref.Households,
                             config: dict) -> tuple[dict, dict, list[dict], np.ndarray, np.ndarray]:
    """Only these three public datasets can affect model/geometry selection."""
    state_weights = np.asarray(config["train_state_weights"])
    hf, bf = ref.sufficient_statistics(public_fit, state_weights)
    ht, bt = ref.sufficient_statistics(public_train, state_weights)
    start = ref.ridge_fit(hf, bf)
    hv, bv = ref.sufficient_statistics(public_validation, state_weights)
    public_all = ref.ridge_fit(np.concatenate([hf, ht, hv]), np.concatenate([bf, bt, bv]))
    p = len(start)
    gc, rc = config["geometry"], config["rollout_selection"]
    probes = ref.public_probe_gradients(rng(seed, 20, config), ht, bt, start,
                                       gc["public_probe_episodes"], gc["public_probe_batch_size"],
                                       gc["parameter_probe_sd"])
    old_geometry, old_details = ref.choose_geometries(
        rng(seed, 21, config), probes, ref.output_gram(public_train), config)
    geometries = {
        "identity": np.ones(p), "small_radius": np.full(p, gc["diagonal_eigenvalue_bounds"][0]),
        "one_step_isotropic": old_geometry["isotropic_public_tuned"],
        "one_step_diagonal": old_geometry["worst_output"],
    }
    isotropic, diagonal, scales = candidate_pools(seed, p, config)
    pool = np.concatenate([isotropic, diagonal])
    validation_statistics = prediction_statistics(public_validation)
    risk, clipping = [], []
    for replicate in range(rc["noise_replicates"]):
        masks, noise = draws(seed, 100 + replicate, len(ht), p, config)
        ws, diagnostics = train_many(ht, bt, start, pool, masks, noise, config)
        risk.append(state_mse(ws, validation_statistics))
        clipping.append(diagnostics["clipping_rate"])
    risk = np.stack(risk)  # replicate, candidate, state
    objective = risk.max(axis=-1).mean(axis=0)
    n = len(isotropic)
    indices = {"rollout_isotropic": int(np.argmin(objective[:n])),
               "rollout_diagonal": n + int(np.argmin(objective[n:]))}
    for name, index in indices.items():
        geometries[name] = pool[index].copy()
    candidate_rows = []
    for i in range(len(pool)):
        row = {"family": "isotropic" if i < n else "diagonal", "candidate": i % n,
               "scalar_scale": float(scales[i % n]), "validation_worst_objective": float(objective[i]),
               "validation_mean_mse": float(risk[:, i].mean()),
               "mean_clipping_rate": float(np.mean(np.array(clipping)[:, i])),
               "selected": bool(i in indices.values()),
               "diagonal_json": json.dumps(pool[i].tolist())}
        row.update({f"validation_mse_{state}": float(risk[:, i, s].mean()) for s, state in enumerate(STATES)})
        candidate_rows.append(row)
    # Evaluate all selected geometries on the SAME selection randomness solely
    # to document the selected objective. This is not a generalization estimate.
    names = list(GEOMETRY_METHODS)
    selected_risks = []
    for replicate in range(rc["noise_replicates"]):
        masks, noise = draws(seed, 100 + replicate, len(ht), p, config)
        ws, _ = train_many(ht, bt, start, np.stack([geometries[m] for m in names]), masks, noise, config)
        selected_risks.append(state_mse(ws, validation_statistics))
    selected_risks = np.stack(selected_risks)
    details = {
        "geometries": {name: value.tolist() for name, value in geometries.items()},
        "public_validation_worst_objective": {
            name: float(selected_risks[:, i].max(axis=-1).mean()) for i, name in enumerate(names)},
        "one_step_details": {"isotropic": old_details["isotropic_public_tuned"],
                             "diagonal": old_details["worst_output"]},
        "selected_candidate_indices": indices,
        "candidate_evaluations_per_family": n,
        "rollout_noise_replicates": rc["noise_replicates"],
        "geometry_selection_completed_before_private_generation": True,
    }
    return geometries, details, candidate_rows, start, public_all


def public_audit(seed: int, public_train: ref.Households, public_audit_data: ref.Households,
                 start: np.ndarray, geometries: dict, config: dict) -> list[dict]:
    """Independent public households AND new noise, never selection input."""
    ht, bt = ref.sufficient_statistics(public_train, np.asarray(config["train_state_weights"]))
    names = list(GEOMETRY_METHODS)
    risks, clipping = [], []
    for replicate in range(config["rollout_selection"]["independent_audit_replicates"]):
        masks, noise = draws(seed, 200 + replicate, len(ht), len(start), config)
        ws, diagnostic = train_many(ht, bt, start, np.stack([geometries[m] for m in names]),
                                    masks, noise, config)
        risks.append(state_mse(ws, prediction_statistics(public_audit_data)))
        clipping.append(diagnostic["clipping_rate"])
    risks = np.stack(risks)
    return [{"method": name, "public_audit_worst_mse": float(risks[:, i].max(axis=-1).mean()),
             "public_audit_mean_mse": float(risks[:, i].mean()),
             "public_audit_clipping_rate": float(np.mean(np.array(clipping)[:, i])),
             **{f"public_audit_mse_{s}": float(risks[:, i, j].mean()) for j, s in enumerate(STATES)}}
            for i, name in enumerate(names)]


def evaluate(weights: np.ndarray, test: ref.Households, transform: dict,
              representation: str, scenario: str, config: dict) -> tuple[dict, np.ndarray]:
    predictions = np.einsum("shwtd,d->shwt", test.x, weights)
    by_house = ((predictions - test.y[None, ...]) ** 2).mean(axis=(2, 3))
    by_state = by_house.mean(axis=1)
    scale = 2.1 if scenario == "cohort_shift" else 1.0
    # Known-generator population component, not an exact finite-sample loss
    # decomposition or the complete Bayes risk (household-bias uncertainty remains).
    missing_component = (0.85 ** 2 * scale ** 2 + 0.20 ** 2) / transform["target_sd"] ** 2
    normal_slope = weights[5] * transform["target_sd"] / transform["feature_sd"][5]
    stale_slope = normal_slope
    if representation == "state_interaction":
        stale_slope += weights[10] * transform["target_sd"] / transform["feature_sd"][10]
    result = {f"mse_{name}": float(by_state[i]) for i, name in enumerate(STATES)}
    result.update({
        "mse_mean": float(by_state.mean()), "mse_worst": float(by_state.max()),
        "mse_weighted": float(np.dot(config["train_state_weights"], by_state)),
        "household_p95_mean_mse": float(np.quantile(by_house.mean(axis=0), .95)),
        "household_p95_worst_mse": float(np.quantile(by_house.max(axis=0), .95)),
        "missing_population_component": float(missing_component),
        "missing_mse_minus_population_component": float(by_state[2] - missing_component),
        "weather_slope_normal": float(normal_slope), "weather_slope_stale": float(stale_slope),
        "oracle_pointwise_weather_slope_normal": float(.85 * scale ** 2 / (scale ** 2 + .18 ** 2)),
        "oracle_pointwise_weather_slope_stale": float(.85 * .4 / (.4 ** 2 + .9 ** 2)),
    })
    return result, by_house


def digest_geometry(geometries: dict) -> str:
    encoded = json.dumps({k: np.asarray(v).tolist() for k, v in geometries.items()}, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def run_seed(seed: int, config: dict) -> dict:
    sizes = config["households"]
    public_raw = {
        "fit": make_data(seed, 1, sizes["public_fit"], "P_fit", config),
        "train": make_data(seed, 2, sizes["public_rollout_train"], "P_rollout_train", config),
        "validation": make_data(seed, 3, sizes["public_validation"], "P_validation", config),
        "audit": make_data(seed, 4, sizes["public_audit"], "P_audit", config),
    }
    selected, traces, candidates, audit_rows = {}, {}, [], []
    for representation in config["representations"]:
        public = {name: represent(raw, representation) for name, raw in public_raw.items()}
        transform = ref.public_standardize(public["fit"], list(public.values()))
        geoms, details, candidate_rows, start, public_all = choose_public_geometries(
            seed, public["fit"], public["train"], public["validation"], config)
        geometry_hash = digest_geometry(geoms)
        audits = public_audit(seed, public["train"], public["audit"], start, geoms, config)
        assert geometry_hash == digest_geometry(geoms)
        for row in audits:
            row.update(seed=seed, representation=representation,
                       public_validation_worst_objective=details["public_validation_worst_objective"][row["method"]])
        candidates.extend({"seed": seed, "representation": representation, **row} for row in candidate_rows)
        audit_rows.extend(audits)
        reference_weights = fit_public_statewise_reference([public["fit"], public["train"], public["validation"]])
        selected[representation] = (geoms, start, public_all, transform, geometry_hash, reference_weights)
        traces[representation] = {"public_geometry": details, "public_transform": transform,
                                  "public_initial_weights": start.tolist(),
                                  "public_refit_all_weights": public_all.tolist(),
                                  "public_statewise_reference_weights": reference_weights.tolist(),
                                  "frozen_geometry_sha256": geometry_hash, "private_results": {}}
    # Protected/test draws are first constructed after every public choice is frozen.
    rows, household_rows, private_ids = [], [], []
    for scenario_index, scenario in enumerate(config["scenarios"]):
        raw_train = make_data(seed, 300 + 2 * scenario_index, sizes["protected_train"],
                              f"T_{scenario}", config, scenario, True)
        raw_test = make_data(seed, 301 + 2 * scenario_index, sizes["unseen_test"],
                             f"E_{scenario}", config, scenario, True)
        private_ids.extend(raw_train.ids + raw_test.ids)
        for representation in config["representations"]:
            geoms, start, public_all, transform, geometry_hash, reference_weights = selected[representation]
            protected = apply_transform(raw_train, representation, transform)
            test = apply_transform(raw_test, representation, transform)
            reference_by_house = reference_household_mse(reference_weights, test)
            reference_by_state = reference_by_house.mean(axis=1)
            hh, b = ref.sufficient_statistics(protected, np.asarray(config["train_state_weights"]))
            masks, noise = draws(seed, 400 + scenario_index, len(hh), len(start), config)
            private_ws, diagnostics = train_many(hh, b, start, np.stack([geoms[m] for m in GEOMETRY_METHODS]),
                                                 masks, noise, config)
            model_weights = {name: private_ws[i] for i, name in enumerate(GEOMETRY_METHODS)}
            diag = {name: {"clipping_rate": float(diagnostics["clipping_rate"][i]),
                           "selected_household_contributions": diagnostics["selected_household_contributions"]}
                    for i, name in enumerate(GEOMETRY_METHODS)}
            model_weights["public_initial"] = start
            model_weights["public_refit_all"] = public_all
            model_weights["nonprivate_ridge"] = ref.ridge_fit(hh, b)
            model_weights["nonprivate_sgd"], diag["nonprivate_sgd"] = ref.train(
                hh, b, start, np.ones_like(start), masks, noise, config, nonprivate=True)
            fraction = config["fixed_shrinkage"]
            model_weights["identity_shrink50"] = start + fraction * (model_weights["identity"] - start)
            diag["identity_shrink50"] = diag["identity"].copy()
            for method in config["methods"]:
                metrics, by_house = evaluate(model_weights[method], test, transform, representation, scenario, config)
                regret = by_house.mean(axis=1) - reference_by_state
                metrics.update({f"public_reference_mse_{s}": float(reference_by_state[i]) for i, s in enumerate(STATES)})
                metrics.update({f"excess_vs_public_{s}": float(regret[i]) for i, s in enumerate(STATES)})
                metrics.update(excess_vs_public_worst=float(regret.max()), excess_vs_public_mean=float(regret.mean()))
                key = {"seed": seed, "scenario": scenario, "representation": representation, "method": method}
                rows.append({**key, **metrics, **diag.get(method, {}), "parameters": len(start)})
                for h, hid in enumerate(test.ids):
                    household_rows.append({**key, "household_id": hid,
                                           **{f"mse_{s}": float(by_house[i, h]) for i, s in enumerate(STATES)},
                                           **{f"public_reference_mse_{s}": float(reference_by_house[i, h]) for i, s in enumerate(STATES)},
                                           "mse_mean": float(by_house[:, h].mean()),
                                           "mse_worst": float(by_house[:, h].max())})
            assert digest_geometry(geoms) == geometry_hash
            traces[representation]["private_results"][scenario] = {
                "train_ids": protected.ids, "test_ids": test.ids,
                "weights": {name: w.tolist() for name, w in model_weights.items()},
                "unchanged_geometry_sha256": geometry_hash,
            }
    public_ids = [hid for dataset in public_raw.values() for hid in dataset.ids]
    all_ids = public_ids + private_ids
    assert len(set(all_ids)) == len(all_ids)
    return {"rows": rows, "household_rows": household_rows, "candidates": candidates,
            "public_audit": audit_rows, "traces": traces,
            "public_ids": {name: data.ids for name, data in public_raw.items()},
            "all_splits_disjoint": True}
