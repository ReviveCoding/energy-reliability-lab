"""CPU reference implementation of public output-distortion geometry.

All data in the included pilot are synthetic. The formal randomized mechanism
protects one add/remove household; each household is averaged before clipping.
The reproducible harness exposes deterministic seeds and synthetic diagnostics.
Its quoted epsilon is a nominal mechanism budget, not a real-private-release
guarantee for a seed-revealing harness. Real deployment needs secret secure
randomness and an explicit release-accounting policy.
"""
from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln, logsumexp

STATES = ("normal", "stale", "missing")


def poisson_gaussian_rdp(q: float, sigma: float, orders: np.ndarray) -> np.ndarray:
    """Integer-order sampled Gaussian RDP upper bound, add/remove adjacency.

    The log-moment sum is exact for the Gaussian-mixture direction. We use the
    standard sampled-Gaussian RDP bound and the elementary conservative
    RDP-to-(epsilon, delta) conversion; no fractional-order interpolation.
    """
    orders = np.asarray(orders)
    if not (0 <= q <= 1) or sigma <= 0:
        raise ValueError("q in [0, 1] and sigma > 0 required")
    if np.any(orders < 2) or np.any(orders != orders.astype(int)):
        raise ValueError("integer Renyi orders >= 2 required")
    if q == 0:
        return np.zeros_like(orders, dtype=float)
    if q == 1:
        return orders.astype(float) / (2 * sigma * sigma)
    result = []
    for alpha in orders.astype(int):
        j = np.arange(alpha + 1, dtype=float)
        log_binom = gammaln(alpha + 1) - gammaln(j + 1) - gammaln(alpha - j + 1)
        terms = log_binom + j * np.log(q) + (alpha - j) * np.log1p(-q)
        terms += (j * j - j) / (2 * sigma * sigma)
        result.append(logsumexp(terms) / (alpha - 1))
    return np.array(result)


def privacy_bound(q: float, sigma: float, steps: int, delta: float,
                  max_order: int = 128) -> dict:
    if steps < 0 or not 0 < delta < 1:
        raise ValueError("nonnegative steps and delta in (0, 1) required")
    orders = np.arange(2, max_order + 1)
    rdp = steps * poisson_gaussian_rdp(q, sigma, orders)
    eps = rdp + np.log(1 / delta) / (orders - 1)
    if q == 0 or steps == 0:
        return {"epsilon": 0.0, "delta": float(delta), "order": None,
                "orders_min": 2, "orders_max": max_order}
    pos = int(np.argmin(eps))
    return {"epsilon": float(eps[pos]), "delta": float(delta),
            "order": int(orders[pos]), "orders_min": 2, "orders_max": max_order}


def clip_households(gradients: np.ndarray, diagonal: np.ndarray,
                    clip: float) -> tuple[np.ndarray, np.ndarray]:
    """Return clipped contributions in original coordinates and norm scales."""
    if clip <= 0 or np.any(np.asarray(diagonal) <= 0):
        raise ValueError("positive clipping threshold and SPD diagonal required")
    norms = np.linalg.norm(gradients / np.sqrt(diagonal), axis=-1)
    scales = np.minimum(1.0, clip / np.maximum(norms, np.finfo(float).tiny))
    return gradients * scales[..., None], scales


def private_step(w: np.ndarray, gradients: np.ndarray, diagonal: np.ndarray,
                 xi: np.ndarray, clip: float, sigma: float, lr: float,
                 normalizer: float) -> tuple[np.ndarray, np.ndarray]:
    clipped, scales = clip_households(gradients, diagonal, clip)
    noisy_sum = clipped.sum(axis=0) + sigma * clip * np.sqrt(diagonal) * xi
    return w - lr * noisy_sum / normalizer, scales


@dataclass
class Households:
    ids: list[str]
    x: np.ndarray  # state, household, window, horizon, parameter
    y: np.ndarray  # household, window, horizon


def _ar(rng: np.random.Generator, shape: tuple[int, ...], rho: float) -> np.ndarray:
    noise = rng.normal(size=shape)
    out = noise.copy()
    for t in range(1, shape[-1]):
        out[..., t] = rho * out[..., t - 1] + np.sqrt(1 - rho * rho) * noise[..., t]
    return out


def generate_households(rng: np.random.Generator, n: int, windows: int,
                        horizon: int, prefix: str, scenario: str,
                        private_population: bool) -> Households:
    """Synthetic paired day-ahead inputs, never an observed weather archive.

    Past-load proxies and calendar are known at issuance. A simulator supplies
    a forecast of future weather, a stale forecast, or no forecast. All three
    views retain exactly the same future load target.
    """
    shift = scenario == "cohort_shift"
    lag_scale = 1.75 if shift else 1.0
    weather_scale = 2.1 if shift else 1.0
    hh_bias = rng.normal(0, 0.32, (n, 1, 1))
    hh_scale = np.exp(rng.normal(0, 0.14, (n, 1, 1)))
    hour = np.arange(horizon)
    sin = np.broadcast_to(np.sin(2 * np.pi * hour / horizon), (n, windows, horizon))
    cos = np.broadcast_to(np.cos(2 * np.pi * hour / horizon), (n, windows, horizon))
    past_proxy = lag_scale * (0.55 * _ar(rng, (n, windows, horizon), 0.82)
                             + hh_scale * sin + hh_bias)
    second_past = 0.65 * past_proxy + 0.5 * rng.normal(size=past_proxy.shape)
    true_weather = weather_scale * _ar(rng, (n, windows, horizon), 0.90)
    normal = true_weather + 0.18 * rng.normal(size=true_weather.shape)
    stale = 0.40 * true_weather + 0.90 * weather_scale * _ar(rng, true_weather.shape, 0.90)
    # Same modest demand coefficient shift in both private scenarios. The large
    # additional shift concerns the input geometry, not a tuned test outcome.
    target_shift = 0.20 if private_population else 0.0
    weather_beta = 0.85 if private_population else 0.75
    y = (3.0 + target_shift + hh_bias + 0.65 * past_proxy + weather_beta * true_weather
         + 0.45 * sin + 0.20 * cos + 0.12 * past_proxy * sin
         + 0.20 * rng.normal(size=true_weather.shape))
    views = []
    ones = np.ones_like(y)
    for state, weather in enumerate((normal, stale, np.zeros_like(normal))):
        views.append(np.stack([
            ones, past_proxy, second_past, sin, cos, weather,
            ones * (state == 1), ones * (state == 2), weather * sin, past_proxy * sin
        ], axis=-1))
    ids = [f"{prefix}_{i:04d}" for i in range(n)]
    return Households(ids, np.stack(views), y)


def public_standardize(public_fit: Households, datasets: list[Households]) -> dict:
    flat = public_fit.x.reshape(-1, public_fit.x.shape[-1])
    mean, sd = flat.mean(axis=0), flat.std(axis=0)
    mean[0], sd[0] = 0.0, 1.0
    sd = np.maximum(sd, 0.05)
    ym, ys = float(public_fit.y.mean()), float(public_fit.y.std())
    for data in datasets:
        data.x = (data.x - mean) / sd
        data.y = (data.y - ym) / ys
    return {"feature_mean": mean.tolist(), "feature_sd": sd.tolist(),
            "target_mean": ym, "target_sd": ys,
            "fit_ids": public_fit.ids}


def sufficient_statistics(data: Households, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average windows and states inside each household, before clipping."""
    states, nh, nw, horizon, p = data.x.shape
    x = data.x.reshape(states, nh, nw * horizon, p)
    y = data.y.reshape(nh, nw * horizon)
    hh = np.einsum("s,shni,shnj->hij", weights, x, x) / (nw * horizon)
    b = np.einsum("s,shni,hn->hi", weights, x, y) / (nw * horizon)
    return hh, b


def ridge_fit(hh: np.ndarray, b: np.ndarray) -> np.ndarray:
    ridge = 1e-3 * np.eye(hh.shape[-1])
    ridge[0, 0] = 0
    return np.linalg.solve(hh.mean(axis=0) + ridge, b.mean(axis=0))


def output_gram(data: Households) -> np.ndarray:
    """Public forecast response metric with equal four-group weights.

    Groups are mean daily energy, mean 17:00-20:00 load, adjacent-hour ramps,
    and the complete hourly forecast. Normalization prevents horizon length
    from silently choosing the importance of a group.
    """
    horizon = data.x.shape[-2]
    energy = np.ones((1, horizon)) / horizon
    peak = np.zeros((1, horizon))
    peak[0, 17:21] = 0.25
    ramps = np.diff(np.eye(horizon), axis=0) / np.sqrt(horizon - 1)
    trajectory = np.eye(horizon) / np.sqrt(horizon)
    w = np.concatenate([energy, peak, ramps, trajectory], axis=0) / 2
    a = np.einsum("kt,shwtd->shwkd", w, data.x)
    return np.einsum("shwki,shwkj->sij", a, a) / (data.x.shape[1] * data.x.shape[2])


def public_probe_gradients(rng: np.random.Generator, hh: np.ndarray, b: np.ndarray,
                          start: np.ndarray, episodes: int, batch: int,
                          probe_sd: float) -> np.ndarray:
    batches = []
    for _ in range(episodes):
        w = start + rng.normal(scale=probe_sd, size=start.shape)
        ids = rng.choice(len(hh), batch, replace=False)
        batches.append(np.einsum("hij,j->hi", hh[ids], w) - b[ids])
    return np.stack(batches)


def distortion(diagonal: np.ndarray, gradients: np.ndarray, gram: np.ndarray,
               clip: float, sigma: float, lr: float, normalizer: float) -> dict:
    """Exact conditional quadratic output deviation for a fixed linear head.

    The reference is the same unclipped, nonprivate batch update, not truth.
    Poisson-sampling variance relative to a population update is not included.
    """
    clipped, scales = clip_households(gradients, diagonal, clip)
    diff = -lr * (clipped - gradients).sum(axis=1) / normalizer
    bias = np.einsum("ei,sij,ej->s", diff, gram, diff) / len(gradients)
    noise = (lr * sigma * clip / normalizer) ** 2 * np.einsum("sii,i->s", gram, diagonal)
    return {"bias": bias, "noise": noise, "total": bias + noise,
            "clipping_rate": float(np.mean(scales < 1.0))}


def choose_geometries(rng: np.random.Generator, gradients: np.ndarray,
                      gram: np.ndarray, config: dict) -> tuple[dict, dict]:
    gc, pc = config["geometry"], config["private_mechanism"]
    low, high = gc["diagonal_eigenvalue_bounds"]
    p = gradients.shape[-1]
    args = (gradients, gram, pc["clip_C"], pc["noise_multiplier"],
            pc["learning_rate"], pc["fixed_public_normalizer"])
    variance = np.mean(gradients ** 2, axis=(0, 1)) + 1e-10
    variance /= np.exp(np.mean(np.log(variance)))
    variance = np.clip(variance, low, high)
    isotropic = [np.full(p, scale) for scale in np.geomspace(low, high, 65)]
    pool = [np.ones(p), variance] + isotropic
    pool += list(np.exp(rng.uniform(np.log(low), np.log(high), (gc["random_candidates"], p))))
    result = {"identity": np.ones(p), "gradient_variance": variance,
              "noise_only": np.full(p, low)}
    details = {}
    reducers = {"normal_output": lambda a: a[0],
                "mean_output": np.mean, "worst_output": np.max}
    for name, reduce in reducers.items():
        values = [float(reduce(distortion(m, *args)["total"])) for m in pool]
        best = pool[int(np.argmin(values))].copy()
        best_value = min(values)
        evaluations = len(pool)
        for step in [0.8, 0.4, 0.2][:gc["coordinate_passes"]]:
            for j in rng.permutation(p):
                for sign in [-1, 1]:
                    trial = best.copy()
                    trial[j] = np.clip(trial[j] * np.exp(step * sign), low, high)
                    value = float(reduce(distortion(trial, *args)["total"]))
                    evaluations += 1
                    if value < best_value:
                        best, best_value = trial, value
        result[name] = best
        details[name] = {"objective": best_value, "evaluations": evaluations}
    values = [float(np.max(distortion(m, *args)["total"])) for m in isotropic]
    result["isotropic_public_tuned"] = isotropic[int(np.argmin(values))]
    details["isotropic_public_tuned"] = {"objective": min(values), "evaluations": len(isotropic)}
    for name, m in result.items():
        stats = distortion(m, *args)
        details.setdefault(name, {})
        details[name].update({k: v.tolist() if isinstance(v, np.ndarray) else v
                              for k, v in stats.items()})
        details[name]["diagonal"] = m.tolist()
    return result, details


def train(hh: np.ndarray, b: np.ndarray, start: np.ndarray, diagonal: np.ndarray,
          masks: np.ndarray, gaussian: np.ndarray, config: dict,
          nonprivate: bool = False) -> tuple[np.ndarray, dict]:
    pc = config["private_mechanism"]
    w = start.copy()
    total, nclip = 0, 0
    for selected, noise in zip(masks, gaussian):
        g = np.einsum("hij,j->hi", hh[selected], w) - b[selected]
        if nonprivate:
            w -= pc["learning_rate"] * g.sum(axis=0) / pc["fixed_public_normalizer"]
        else:
            w, scales = private_step(w, g, diagonal, noise, pc["clip_C"],
                                     pc["noise_multiplier"], pc["learning_rate"],
                                     pc["fixed_public_normalizer"])
            total += len(scales)
            nclip += int(np.sum(scales < 1.0))
    return w, {"selected_household_contributions": total,
               "clipping_rate": nclip / total if total else 0.0}


def evaluate(w: np.ndarray, test: Households) -> dict:
    pred = np.einsum("shwtd,d->shwt", test.x, w)
    errors = (pred - test.y[None, ...]) ** 2
    by_house = errors.mean(axis=(2, 3))
    by_state = by_house.mean(axis=1)
    result = {f"mse_{name}": float(by_state[i]) for i, name in enumerate(STATES)}
    result["mse_mean"] = float(np.mean(by_state))
    result["mse_worst"] = float(np.max(by_state))
    result["household_p95_mean_mse"] = float(np.quantile(by_house.mean(axis=0), .95))
    result["household_p95_worst_mse"] = float(np.quantile(by_house.max(axis=0), .95))
    return result


def run_seed(seed: int, config: dict) -> tuple[list[dict], dict]:
    sizes = config["households"]
    kwargs = {"windows": config["windows_per_household"], "horizon": config["horizon"]}
    pfit = generate_households(np.random.default_rng(seed * 100 + 1), sizes["public_fit"],
                               prefix="P_fit", scenario="matched", private_population=False, **kwargs)
    pgeom = generate_households(np.random.default_rng(seed * 100 + 2), sizes["public_geometry"],
                                prefix="P_geometry", scenario="matched", private_population=False, **kwargs)
    private = {}
    for sidx, scenario in enumerate(config["scenarios"]):
        private[scenario] = (
            generate_households(np.random.default_rng(seed * 100 + 10 + 2*sidx), sizes["protected_train"],
                                prefix=f"T_{scenario}", scenario=scenario, private_population=True, **kwargs),
            generate_households(np.random.default_rng(seed * 100 + 11 + 2*sidx), sizes["unseen_test"],
                                prefix=f"E_{scenario}", scenario=scenario, private_population=True, **kwargs))
    # The public-only transformer sees no protected or test statistics.
    transform = public_standardize(pfit, [pfit, pgeom] + [d for pair in private.values() for d in pair])
    all_ids = [d.ids for d in [pfit, pgeom] + [v for pair in private.values() for v in pair]]
    assert len(set(sum(all_ids, []))) == sum(map(len, all_ids))
    weights = np.asarray(config["train_state_weights"])
    hf, bf = sufficient_statistics(pfit, weights)
    hg, bg = sufficient_statistics(pgeom, weights)
    start = ridge_fit(hf, bf)
    public_all = ridge_fit(np.concatenate([hf, hg]), np.concatenate([bf, bg]))
    gc, pc = config["geometry"], config["private_mechanism"]
    probes = public_probe_gradients(np.random.default_rng(seed * 100 + 3), hg, bg, start,
                                    gc["public_probe_episodes"], gc["public_probe_batch_size"], gc["parameter_probe_sd"])
    geometries, details = choose_geometries(np.random.default_rng(seed * 100 + 4), probes,
                                           output_gram(pgeom), config)
    rows = []
    traces = {"geometry": details, "public_transform": transform,
              "public_initial_weights": start.tolist(),
              "public_refit_all_weights": public_all.tolist(),
              "public_geometry_ids": pgeom.ids,
              "frozen_geometry_shared_across_scenarios": True,
              "private_results": {}}
    for sidx, (scenario, (protected, test)) in enumerate(private.items()):
        hh, b = sufficient_statistics(protected, weights)
        # Every method in a scenario receives the same Poisson masks and Gaussian
        # base random vectors. These are fixed simulation replicates, not tuning.
        rng = np.random.default_rng(seed * 100 + 50 + sidx)
        masks = rng.random((pc["steps"], len(hh))) < pc["poisson_probability"]
        gaussian = rng.normal(size=(pc["steps"], len(start)))
        weights_out = {}
        for name in config["other_arms"] + config["private_arms"]:
            if name == "public_initial":
                w, diag = start, {}
            elif name == "public_refit_all":
                w, diag = public_all, {}
            elif name == "nonprivate":
                w, diag = train(hh, b, start, np.ones_like(start), masks, gaussian, config, True)
            else:
                w, diag = train(hh, b, start, geometries[name], masks, gaussian, config)
            row = {"seed": seed, "scenario": scenario, "method": name, **evaluate(w, test), **diag}
            rows.append(row)
            weights_out[name] = w.tolist()
        traces["private_results"][scenario] = {"train_ids": protected.ids,
                                                "unseen_ids": test.ids,
                                                "weights": weights_out}
    return rows, traces
