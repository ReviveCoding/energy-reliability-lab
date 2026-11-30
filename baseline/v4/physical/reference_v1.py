"""Finite-anchor physical response repair and budgeted experiment selection.

The battery is simulated. Feasible controls are constructed with conservative
efficiency bounds over every intermediate state, not slotwise clipping of a
completed schedule. All active selectors are label-free. Raw adapter and
SOC-clipped outputs are distinguished; SOC clipping is not energy-balance proof.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import null_space

H, DT, CAPACITY = 12, 0.5, 10.0


@dataclass
class PairBank:
    s0: np.ndarray
    temperature: np.ndarray
    u0: np.ndarray
    u1: np.ndarray


def make_controls(rng, initial_soc, count):
    """Bounds valid for charge/discharge efficiencies in [0.80, 0.98]."""
    out = np.zeros((count, H))
    low = CAPACITY * initial_soc.copy()
    high = low.copy()
    block = rng.normal(0, 1.8, (count, 4))
    request = np.repeat(block, 3, axis=1) + rng.normal(0, 0.25, (count, H))
    for t in range(H):
        want = np.clip(request[:, t], -3, 3)
        positive_limit = np.maximum(0, (9.0 - high) / (0.98 * DT))
        negative_limit = np.maximum(0, (low - 1.0) * 0.80 / DT)
        use = np.where(want >= 0, np.minimum(want, positive_limit),
                       -np.minimum(-want, negative_limit))
        out[:, t] = use
        p, m = np.maximum(use, 0), np.maximum(-use, 0)
        low += DT * (0.80 * p - m / 0.80)
        high += DT * (0.98 * p - m / 0.98)
    return out


def make_bank(rng, n, hot=False):
    s = rng.uniform(0.15, 0.85, n)
    temperature = rng.uniform(33, 43, n) if hot else rng.uniform(8, 32, n)
    return PairBank(s, temperature, make_controls(rng, s, n), make_controls(rng, s, n))


def baseline(s0, u):
    return CAPACITY * s0[:, None] + np.cumsum(DT * (
        0.93 * np.maximum(u, 0) - np.maximum(-u, 0) / 0.94), axis=1)


def simulator(s0, temperature, u, degraded=False):
    state = CAPACITY * s0.copy()
    result = np.zeros_like(u)
    tc = (temperature - 20.0) / 10
    for t in range(H):
        soc = state / CAPACITY
        charge_eff = 0.93 + 0.03 * (soc - 0.5) + 0.018 * tc
        discharge_eff = 0.94 - 0.02 * (soc - 0.5) + 0.010 * tc
        if degraded:
            charge_eff -= 0.025 + 0.015 * np.sin(np.pi * soc)
            discharge_eff -= 0.020 + 0.010 * np.cos(np.pi * soc) ** 2
        charge_eff = np.clip(charge_eff, 0.80, 0.98)
        discharge_eff = np.clip(discharge_eff, 0.80, 0.98)
        state += DT * (charge_eff * np.maximum(u[:, t], 0)
                       - np.maximum(-u[:, t], 0) / discharge_eff)
        result[:, t] = state
    return result


def features(s0, temperature, u):
    n = len(s0)
    cp = np.cumsum(DT * np.maximum(u, 0), axis=1)
    cm = np.cumsum(DT * np.maximum(-u, 0), axis=1)
    c0 = np.broadcast_to((s0 - 0.5)[:, None], (n, H))
    tc = np.broadcast_to(((temperature - 20) / 10)[:, None], (n, H))
    square = np.cumsum(u * u * DT, axis=1) / 9
    early = np.cumsum(u * DT * np.linspace(-1, 1, H)[None, :], axis=1)
    return np.stack([
        np.ones((n, H)), c0, tc, cp, cm, cp * c0, cm * c0,
        cp * tc, cm * tc, cp * cp / 10, cm * cm / 10,
        cp * cm / 10, square, early, cp * c0 * c0, cm * c0 * c0,
    ], axis=-1)


def anchor_system():
    s = np.full(3, 0.5)
    t = np.full(3, 20.0)
    u = np.array([np.full(H, x) for x in (0.2, 0.5, 0.8)])
    phi = features(s, t, u).reshape(-1, 16)
    return s, t, u, phi, null_space(phi)


def response_features(bank):
    return (features(bank.s0, bank.temperature, bank.u1)[:, -1, :]
            - features(bank.s0, bank.temperature, bank.u0)[:, -1, :])


def response_residual(bank, degraded=False):
    y1 = simulator(bank.s0, bank.temperature, bank.u1, degraded)[:, -1]
    y0 = simulator(bank.s0, bank.temperature, bank.u0, degraded)[:, -1]
    b1, b0 = baseline(bank.s0, bank.u1)[:, -1], baseline(bank.s0, bank.u0)[:, -1]
    return (y1 - y0) - (b1 - b0)


def ridge_fit(d, r, noise_std=0.04, prior_precision=1.0):
    return np.linalg.solve(d.T @ d + prior_precision * noise_std ** 2 * np.eye(d.shape[1]), d.T @ r)


def information_scores(x, v, chosen, noise_std=0.04):
    p = x.shape[1]
    g = np.eye(p) + x[chosen].T @ x[chosen] / noise_std ** 2
    inv = np.linalg.inv(g)
    q = x @ inv
    numerator = np.einsum('ij,jk,ik->i', q, v, q)
    denominator = noise_std ** 2 + np.einsum('ij,ij->i', q, x)
    return numerator / denominator


def evaluate(bank, nspace, z, degraded=False):
    b0, b1 = baseline(bank.s0, bank.u0), baseline(bank.s0, bank.u1)
    y0 = simulator(bank.s0, bank.temperature, bank.u0, degraded)
    y1 = simulator(bank.s0, bank.temperature, bank.u1, degraded)
    p0 = b0 + features(bank.s0, bank.temperature, bank.u0) @ nspace @ z
    p1 = b1 + features(bank.s0, bank.temperature, bank.u1) @ nspace @ z
    truth = y1[:, -1] - y0[:, -1]
    pred = p1[:, -1] - p0[:, -1]
    clipped0, clipped1 = np.clip(p0, 0, CAPACITY), np.clip(p1, 0, CAPACITY)
    return {
        "response_mae_kwh": float(np.mean(np.abs(pred - truth))),
        "response_rmse_kwh": float(np.sqrt(np.mean((pred - truth) ** 2))),
        "trajectory_mae_kwh": float(np.mean(np.abs(np.concatenate([p0-y0, p1-y1])))),
        "raw_soc_violation_rate": float(np.mean(np.concatenate([(p0<0)|(p0>CAPACITY),(p1<0)|(p1>CAPACITY)]))),
        "raw_operating_band_violation_rate": float(np.mean(np.concatenate([(p0<1)|(p0>9),(p1<1)|(p1>9)]))),
        "clipped_response_mae_kwh": float(np.mean(np.abs(clipped1[:, -1]-clipped0[:, -1]-truth))),
        "projection_fraction": float(np.mean(np.concatenate([p0 != clipped0,p1 != clipped1]))),
        "true_trajectory_min_kwh": float(min(y0.min(),y1.min())),
        "true_trajectory_max_kwh": float(max(y0.max(),y1.max())),
    }


def run_physical(config):
    rows, query_log = [], []
    s_a, t_a, u_a, phi_a, nspace = anchor_system()
    for seed in config["seed_list"]:
        rng = np.random.default_rng(21000 + seed)
        pc = config["physical"]
        candidates = make_bank(rng, pc["candidate_pairs"])
        design = make_bank(rng, pc["design_pairs"])
        tests = {"same_simulator": make_bank(rng, pc["test_pairs_per_scenario"]),
                 "hot_degraded_simulator": make_bank(rng, pc["test_pairs_per_scenario"], hot=True)}
        x, xd = response_features(candidates), response_features(design)
        d, dd = x @ nspace, xd @ nspace
        # Preassigned common noise: each selected query reads only its own response.
        r = response_residual(candidates)
        observed = r + rng.normal(0, pc["pair_observation_noise_std_kwh"], len(r))
        matrices = {"full_feature_information": (x, xd.T @ xd / len(xd)),
                    "editable_feature_information": (d, dd.T @ dd / len(dd))}
        for scenario, test in tests.items():
            stats = evaluate(test, nspace, np.zeros(nspace.shape[1]), scenario == "hot_degraded_simulator")
            rows.append(dict(seed=seed, selector="frozen_base", budget=0, scenario=scenario,
                             anchor_max_change_kwh=0.0, editable_dimension=nspace.shape[1], **stats))
        shared_start = list(rng.choice(len(x), size=2, replace=False))
        for method in pc["selectors"]:
            chosen = []
            method_rng = np.random.default_rng(51000 + seed)
            for step in range(1, max(pc["query_budgets"])+1):
                if step <= 2:
                    pick = shared_start[step-1]
                elif method == "uniform":
                    available = np.setdiff1d(np.arange(len(x)), chosen)
                    pick = int(method_rng.choice(available))
                else:
                    xx, v = matrices[method]
                    score = information_scores(xx, v, chosen, pc["pair_observation_noise_std_kwh"])
                    score[chosen] = -np.inf
                    pick = int(np.argmax(score))
                chosen.append(pick)
                z = ridge_fit(d[chosen], observed[chosen], pc["pair_observation_noise_std_kwh"])
                query_log.append(dict(seed=seed, selector=method, query=step, candidate_index=pick))
                if step in pc["query_budgets"]:
                    anchor_change = float(np.max(np.abs(phi_a @ nspace @ z)))
                    for scenario, test in tests.items():
                        stats = evaluate(test, nspace, z, scenario == "hot_degraded_simulator")
                        rows.append(dict(seed=seed, selector=method, budget=step, scenario=scenario,
                                         anchor_max_change_kwh=anchor_change, editable_dimension=nspace.shape[1], **stats))
    return rows, query_log


def residual_floor(d, r):
    """Unweighted, unregularized LS floor; not the regularized fit residual."""
    residual = r - d @ np.linalg.pinv(d) @ r
    return float(residual @ residual)


def mechanism_checks():
    d = np.array([[1.0], [1.0]])
    r = np.array([1.0, -1.0])
    _, _, _, phi, ns = anchor_system()
    return {
        "conflicting_response_floor": residual_floor(d, r),
        "full_rank_anchor_editable_dimension": int(null_space(np.eye(3)).shape[1]),
        "anchor_matrix_rank": int(np.linalg.matrix_rank(phi)),
        "feature_dimension": int(phi.shape[1]),
        "editable_dimension": int(ns.shape[1]),
        "nullspace_residual": float(np.max(np.abs(phi @ ns))),
    }
