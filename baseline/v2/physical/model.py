"""Anchor-preserving signed-area extension and independent calibration guard.

The frozen baseline, original features, anchors, simulator and feasible query
generator are imported verbatim from the archived v1 reference. The new term
vanishes on every original pure-charge anchor at every prefix.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm, t
import original_reference as ref


def area_feature(u, divisor=10.0):
    dc = ref.DT * np.maximum(u, 0.0)
    dd = ref.DT * np.maximum(-u, 0.0)
    c_before = np.cumsum(dc, axis=1) - dc
    d_before = np.cumsum(dd, axis=1) - dd
    return np.cumsum(c_before * dd - d_before * dc, axis=1) / divisor


def basis(s0, temperature, u, nspace, kind="original", divisor=10.0):
    base = ref.features(s0, temperature, u) @ nspace
    area = area_feature(u, divisor)[..., None]
    if kind == "original":
        return base
    if kind == "area":
        return np.concatenate([base, area], axis=-1)
    if kind == "area_only":
        return area
    raise ValueError(kind)


def response_basis(bank, nspace, kind, divisor=10.0):
    return (basis(bank.s0, bank.temperature, bank.u1, nspace, kind, divisor)[:, -1]
            - basis(bank.s0, bank.temperature, bank.u0, nspace, kind, divisor)[:, -1])


def factorial_banks(base):
    hot = ref.PairBank(base.s0.copy(), 33.0 + (base.temperature - 8.0) * (10.0 / 24.0),
                       base.u0.copy(), base.u1.copy())
    return {"matched": (base, False), "temperature_only": (hot, False),
            "degradation_only": (base, True), "temperature_and_degradation": (hot, True)}


def select_queries(x, design_x, budget, shared_start, kind, rng, sigma):
    selected = []
    v = design_x.T @ design_x / len(design_x)
    for step in range(budget):
        if step < len(shared_start):
            choice = int(shared_start[step])
        elif kind == "uniform":
            remaining = np.setdiff1d(np.arange(len(x)), selected)
            choice = int(rng.choice(remaining))
        else:
            scores = ref.information_scores(x, v, selected, sigma)
            scores[selected] = -np.inf
            choice = int(np.argmax(scores))
        selected.append(choice)
    return np.asarray(selected, dtype=int)


@dataclass(frozen=True)
class CalibrationDecision:
    shrink: float
    selected_upper_mse_difference: float
    rows: tuple


def calibrate_mse_guard(predicted_residual, observed_residual, grid, family_alpha=0.05):
    """Uses calibration only. The t-bound is approximate, not a guarantee.

    Zero-mean independent measurement noise cancels in expectation for the
    paired squared-loss difference; this does not make an MAE guarantee.
    """
    h = np.asarray(predicted_residual, dtype=float)
    r = np.asarray(observed_residual, dtype=float)
    if h.shape != r.shape or h.ndim != 1 or len(h) < 3:
        raise ValueError("Calibration needs matching vectors with at least 3 pairs")
    positive = [float(a) for a in grid if a > 0]
    critical = float(t.ppf(1-family_alpha/len(positive), len(r)-1))
    rows = []
    best_lambda, best_upper = 0.0, 0.0
    for shrink in grid:
        shrink = float(shrink)
        delta = shrink**2 * h*h - 2*shrink*h*r
        mean = float(delta.mean())
        se = float(delta.std(ddof=1)/np.sqrt(len(r)))
        upper = mean+critical*se if shrink > 0 else 0.0
        rows.append({"lambda": shrink, "mean_mse_difference": mean,
                     "standard_error": se, "upper_mse_difference": upper,
                     "accepted": bool(shrink > 0 and upper < 0)})
        if upper < best_upper:
            best_lambda, best_upper = shrink, upper
    return CalibrationDecision(best_lambda, best_upper, tuple(rows))


def predictions(bank, nspace, kind, weights, shrink=1.0, divisor=10.0):
    outputs = []
    for u in (bank.u0, bank.u1):
        base = ref.baseline(bank.s0, u)
        correction = basis(bank.s0, bank.temperature, u, nspace, kind, divisor) @ weights
        outputs.append(base + shrink*correction)
    return outputs


def evaluate(bank, degraded, nspace, kind, weights, shrink=1.0, divisor=10.0):
    p0, p1 = predictions(bank, nspace, kind, weights, shrink, divisor)
    y0 = ref.simulator(bank.s0, bank.temperature, bank.u0, degraded)
    y1 = ref.simulator(bank.s0, bank.temperature, bank.u1, degraded)
    residual = p1[:, -1]-p0[:, -1]-(y1[:, -1]-y0[:, -1])
    trajectory = np.concatenate([p0-y0, p1-y1])
    predicted = np.concatenate([p0, p1])
    increments = np.diff(np.concatenate([
        np.concatenate([ref.CAPACITY*bank.s0[:, None], p0], axis=1),
        np.concatenate([ref.CAPACITY*bank.s0[:, None], p1], axis=1)
    ]), axis=1)
    controls = np.concatenate([bank.u0, bank.u1])
    low = ref.DT*(0.80*np.maximum(controls,0)-np.maximum(-controls,0)/0.80)
    high = ref.DT*(0.98*np.maximum(controls,0)-np.maximum(-controls,0)/0.98)
    sa,ta,ua,_,_ = ref.anchor_system()
    anchor_change = shrink*basis(sa,ta,ua,nspace,kind,divisor)@weights
    return {
        "response_mae_kwh": float(np.abs(residual).mean()),
        "response_mse_kwh2": float((residual**2).mean()),
        "trajectory_mae_kwh": float(np.abs(trajectory).mean()),
        "raw_capacity_violation_rate": float(((predicted < -1e-10)|(predicted > 10+1e-10)).mean()),
        "raw_operating_violation_rate": float(((predicted < 1-1e-10)|(predicted > 9+1e-10)).mean()),
        "increment_envelope_violation_rate": float(((increments < low-1e-10)|(increments > high+1e-10)).mean()),
        "anchor_max_change_kwh": float(np.abs(anchor_change).max()),
        "true_min_kwh": float(min(y0.min(), y1.min())),
        "true_max_kwh": float(max(y0.max(), y1.max())),
    }


def witnesses(config):
    wc = config["witness"]
    half = ref.H//2
    amp = wc["unit_power_kw"]
    unit = np.r_[np.full(half, amp),np.full(half,-amp)]
    margin = wc["geometry_margin"]
    charge = margin*(9-5)/0.98
    discharge = margin*(5-1)*0.80
    larger = np.r_[np.full(half,charge/(half*ref.DT)),
                   np.full(half,-discharge/(half*ref.DT))]
    result={}
    for name,u in (("unit_power_reversal",unit),("geometry_larger_reversal",larger)):
        result[name] = ref.PairBank(np.array([wc["initial_soc"]]),
            np.array([wc["temperature_c"]]),u[::-1][None,:].copy(),u[None,:].copy())
    return result


def known_sigma_power(effect, sigma, n, alpha):
    z = norm.ppf(1-alpha/2)
    noncentrality = abs(effect)*np.sqrt(n)/sigma
    return float(norm.cdf(-z-noncentrality)+norm.sf(z-noncentrality))


def minimum_repetitions_for_power(effect, sigma, alpha, target):
    if effect == 0:
        return None
    lo,hi = 1,1
    while known_sigma_power(effect,sigma,hi,alpha) < target:
        hi *= 2
    while lo < hi:
        mid=(lo+hi)//2
        if known_sigma_power(effect,sigma,mid,alpha) >= target:
            hi=mid
        else:
            lo=mid+1
    return lo
