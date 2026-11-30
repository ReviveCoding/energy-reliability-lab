"""Physical v3 mechanisms. Experimental candidates, not certified safety rules."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.stats import norm, t
import reference_v1 as ref


def teacher(s0, temperature, u, strength=1.0, degraded=False):
    """Strength 1 equals archived v1; 0 removes every SOC-dependent term.

    These are controlled synthetic mechanisms. The fitting functions receive
    observations, never the strength or degradation scenario identifier.
    """
    state = ref.CAPACITY*np.asarray(s0, dtype=float).copy()
    tc = (np.asarray(temperature)-20)/10
    out = np.zeros_like(u, dtype=float)
    for step in range(ref.H):
        soc = state/ref.CAPACITY
        c_ref = .93 + .018*tc - (.040 if degraded else 0.0)
        d_ref = .94 + .010*tc - (.020 if degraded else 0.0)
        c_deviation = .03*(soc-.5)
        d_deviation = -.02*(soc-.5)
        if degraded:
            c_deviation -= .015*(np.sin(np.pi*soc)-1)
            d_deviation -= .010*np.cos(np.pi*soc)**2
        eta_c = np.clip(c_ref+strength*c_deviation, .80, .98)
        eta_d = np.clip(d_ref+strength*d_deviation, .80, .98)
        state += ref.DT*(eta_c*np.maximum(u[:, step], 0)
                         - np.maximum(-u[:, step], 0)/eta_d)
        out[:, step] = state
    return out


def area(u):
    dc, dd = ref.DT*np.maximum(u, 0), ref.DT*np.maximum(-u, 0)
    c, d = np.cumsum(dc, axis=1)-dc, np.cumsum(dd, axis=1)-dd
    return np.cumsum(c*dd-d*dc, axis=1)/10.0


def old_basis(s0, temperature, u, nullspace):
    return ref.features(s0, temperature, u)@nullspace


def response_basis(bank, nullspace):
    x = (old_basis(bank.s0, bank.temperature, bank.u1, nullspace)[:, -1]
         - old_basis(bank.s0, bank.temperature, bank.u0, nullspace)[:, -1])
    a = area(bank.u1)[:, -1]-area(bank.u0)[:, -1]
    return x, a


def subset(bank, ids):
    ids = np.asarray(ids, dtype=int)
    return ref.PairBank(bank.s0[ids], bank.temperature[ids],
                        bank.u0[ids], bank.u1[ids])


def residual_response(bank, strength=1.0, degraded=False):
    y0 = teacher(bank.s0, bank.temperature, bank.u0, strength, degraded)[:, -1]
    y1 = teacher(bank.s0, bank.temperature, bank.u1, strength, degraded)[:, -1]
    b0, b1 = ref.baseline(bank.s0, bank.u0)[:, -1], ref.baseline(bank.s0, bank.u1)[:, -1]
    return y1-y0-(b1-b0)


def factorial_banks(base):
    hot = ref.PairBank(base.s0.copy(), 33+(base.temperature-8)*10/24,
                       base.u0.copy(), base.u1.copy())
    return {"matched": (base, False), "temperature_only": (hot, False),
            "degradation_only": (base, True),
            "temperature_and_degradation": (hot, True)}


def conservative_path_bounds(s0, u):
    initial = ref.CAPACITY*np.asarray(s0)[:, None]
    lo = initial+np.cumsum(ref.DT*(.8*np.maximum(u, 0)-np.maximum(-u, 0)/.8), axis=1)
    hi = initial+np.cumsum(ref.DT*(.98*np.maximum(u, 0)-np.maximum(-u, 0)/.98), axis=1)
    return lo, hi


def diagnostic_candidates(margin=.95):
    h = ref.H//2
    unit = np.r_[np.ones(h), -np.ones(h)]
    charge = margin*(9-5)/.98
    discharge = margin*(5-1)*.8
    large = np.r_[np.full(h, charge/(h*ref.DT)),
                  np.full(h, -discharge/(h*ref.DT))]
    return {name: ref.PairBank(np.array([.5]), np.array([20.]),
                              u[::-1][None].copy(), u[None].copy())
            for name, u in [("unit_reversal", unit), ("safe_large_reversal", large)]}


def select_diagnostic(nullspace, sigma, margin=.95):
    candidates = diagnostic_candidates(margin)
    rows = []
    for name, bank in candidates.items():
        x, a = response_basis(bank, nullspace)
        lows, highs = zip(*(conservative_path_bounds(bank.s0, u) for u in (bank.u0, bank.u1)))
        feasible = min(v.min() for v in lows)>=1-1e-10 and max(v.max() for v in highs)<=9+1e-10
        old_null = float(np.linalg.norm(x))<1e-10
        # Each pair requires two physical rollouts. No teacher outcome is read.
        score = float(a[0]**2/(sigma*sigma*2)) if feasible and old_null else -np.inf
        rows.append({"witness": name, "old_response_norm": float(np.linalg.norm(x)),
                     "area_response": float(a[0]), "conservative_min_kwh": float(min(v.min() for v in lows)),
                     "conservative_max_kwh": float(max(v.max() for v in highs)),
                     "feasible": feasible, "design_score": score})
    best = max(rows, key=lambda row: row["design_score"])
    if not np.isfinite(best["design_score"]):
        raise RuntimeError("No feasible old-null diagnostic")
    return best["witness"], candidates[best["witness"]], rows


def residualize(x_design, a_design):
    # A Moore-Penrose projection, without a hidden ridge penalty.
    gamma = np.linalg.lstsq(x_design, a_design, rcond=1e-12)[0]
    residual = a_design-x_design@gamma
    return gamma, {"residual_rms": float(np.sqrt(np.mean(residual**2))),
                   "old_new_inner_product_max": float(np.max(np.abs(x_design.T@residual))/len(a_design)),
                   "old_design_rank": int(np.linalg.matrix_rank(x_design)),
                   "augmented_design_rank": int(np.linalg.matrix_rank(np.column_stack([x_design, a_design])))}


def select_ted(x, design, budget, initial, sigma):
    selected = []
    covariance = design.T@design/len(design)
    for step in range(budget):
        if step<len(initial):
            idx = int(initial[step])
        else:
            scores = ref.information_scores(x, covariance, selected, sigma)
            scores[selected] = -np.inf
            idx = int(np.argmax(scores))
        selected.append(idx)
    return np.asarray(selected, dtype=int)


@dataclass
class Fitted:
    kind: str
    old_weights: np.ndarray
    area_weight: float = 0.0
    gray_weights: np.ndarray | None = None
    new_penalty: float | None = None


def fit_old(x, y, sigma):
    return Fitted("old", np.linalg.solve(x.T@x+sigma**2*np.eye(x.shape[1]), x.T@y))


def fit_area(x, a, y, sigma, gamma, new_penalty=1.0):
    """Residualized fit with correctly transformed original prior.

    theta_raw=theta_residualized-gamma*b. At new_penalty=1 this is
    algebraically the original raw-area ridge fit; extra shrink is explicit.
    """
    d = x.shape[1]
    transformed = np.column_stack([x, a-x@gamma])
    transform = np.eye(d+1)
    transform[:-1, -1] = -gamma
    raw_penalty = np.diag(np.r_[np.ones(d), new_penalty])
    penalty = transform.T@raw_penalty@transform
    coefficients = np.linalg.solve(transformed.T@transformed+sigma**2*penalty,
                                   transformed.T@y)
    raw = transform@coefficients
    return Fitted("area", raw[:-1], float(raw[-1]), new_penalty=new_penalty)


def gray_basis(s0, temperature, u):
    # Baseline charge coefficient is fixed by the immutable pure-charge anchors.
    # Remaining parameters: discharge offset and two temperature sensitivities.
    c, d = np.cumsum(ref.DT*np.maximum(u, 0), axis=1), np.cumsum(ref.DT*np.maximum(-u, 0), axis=1)
    tc = ((temperature-20)/10)[:, None]
    return np.stack([d, c*tc, d*tc], axis=-1)


def gray_response_basis(bank):
    return (gray_basis(bank.s0, bank.temperature, bank.u1)[:, -1]
            - gray_basis(bank.s0, bank.temperature, bank.u0)[:, -1])


def gray_constraint():
    rows, low, high = [], [], []
    for tc in (-1.2, 2.3):
        rows += [[0, tc, 0], [-1, 0, -tc]]
        low += [.8-.93, 1/.98-1/.94]
        high += [.98-.93, 1/.8-1/.94]
    return np.asarray(rows), np.asarray(low), np.asarray(high)


def fit_gray(x, y, sigma, old_dimension):
    hessian = x.T@x+sigma**2*np.eye(3)
    linear = x.T@y
    matrix, low, high = gray_constraint()
    result = minimize(lambda z: .5*z@hessian@z-linear@z, np.zeros(3),
                      jac=lambda z: hessian@z-linear,
                      constraints=[LinearConstraint(matrix, low, high)],
                      method="SLSQP", options={"ftol": 1e-12, "maxiter": 200})
    violation = float(max(np.max(low-matrix@result.x), np.max(matrix@result.x-high), 0))
    if not result.success or violation>1e-8:
        raise RuntimeError(f"Gray-box solver failed: {result.message}, violation={violation}")
    return Fitted("gray", np.zeros(old_dimension), gray_weights=result.x.copy())


def predict_response(model, x, a, gray_x=None):
    if model.kind=="gray":
        return gray_x@model.gray_weights
    return x@model.old_weights+a*model.area_weight


def diagnose(observations, sigma, alpha):
    n = len(observations)
    mean = float(np.mean(observations))
    half = float(norm.ppf(1-alpha/2)*sigma/np.sqrt(n))
    z = float(mean*np.sqrt(n)/sigma)
    return {"n_diagnostic_pairs": n, "diagnostic_mean_kwh": mean,
            "diagnostic_z": z, "diagnostic_p": float(2*norm.sf(abs(z))),
            "diagnostic_ci_lower": mean-half, "diagnostic_ci_upper": mean+half,
            "diagnostic_detected": bool(abs(mean)>half)}


def admission(candidate_predictions, old_prediction, observed, alpha, margin):
    """Bonferroni Student-t heuristic; no distribution-free guarantee."""
    rows = []
    critical = float(t.ppf(1-alpha/len(candidate_predictions), len(observed)-1))
    for key, prediction in candidate_predictions.items():
        # Independent zero-mean observation noise cancels in expected difference.
        difference = (prediction-observed)**2-(old_prediction-observed)**2
        mean = float(difference.mean())
        se = float(difference.std(ddof=1)/np.sqrt(len(difference)))
        upper = mean+critical*se
        rows.append({"penalty": float(key), "mean_mse_difference": mean,
                     "standard_error": se, "critical_value": critical,
                     "upper_mse_difference": upper, "accepted": bool(upper < -margin)})
    accepted = [row for row in rows if row["accepted"]]
    selected = min(accepted, key=lambda row: row["upper_mse_difference"])["penalty"] if accepted else None
    return selected, rows


def evaluate(bank, strength, degraded, model, nullspace):
    truths, predictions, changes = [], [], []
    for u in (bank.u0, bank.u1):
        y = teacher(bank.s0, bank.temperature, u, strength, degraded)
        if model.kind=="gray":
            correction = gray_basis(bank.s0, bank.temperature, u)@model.gray_weights
        else:
            correction = old_basis(bank.s0, bank.temperature, u, nullspace)@model.old_weights+area(u)*model.area_weight
        p = ref.baseline(bank.s0, u)+correction
        truths.append(y); predictions.append(p)
        changes.append(np.diff(np.column_stack([ref.CAPACITY*bank.s0, p]), axis=1))
    error = (predictions[1][:, -1]-predictions[0][:, -1]
             -(truths[1][:, -1]-truths[0][:, -1]))
    p = np.concatenate(predictions)
    inc = np.concatenate(changes)
    u = np.concatenate([bank.u0, bank.u1])
    low = ref.DT*(.8*np.maximum(u, 0)-np.maximum(-u, 0)/.8)
    high = ref.DT*(.98*np.maximum(u, 0)-np.maximum(-u, 0)/.98)
    sa, ta, ua, _, _ = ref.anchor_system()
    ach = gray_basis(sa, ta, ua)@model.gray_weights if model.kind=="gray" else (
        old_basis(sa, ta, ua, nullspace)@model.old_weights+area(ua)*model.area_weight)
    return {"response_mae_kwh": float(np.abs(error).mean()),
            "response_mse_kwh2": float(np.mean(error**2)),
            "trajectory_mae_kwh": float(np.mean(np.abs(p-np.concatenate(truths)))),
            "operating_violation_rate": float(np.mean((p<1-1e-9)|(p>9+1e-9))),
            "capacity_violation_rate": float(np.mean((p< -1e-9)|(p>10+1e-9))),
            "increment_violation_rate": float(np.mean((inc<low-1e-9)|(inc>high+1e-9))),
            "anchor_max_change_kwh": float(np.max(np.abs(ach))),
            "true_operating_violation_rate": float(np.mean((np.concatenate(truths)<1-1e-9)|(np.concatenate(truths)>9+1e-9)))}
