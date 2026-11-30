"""Two-tail, support-aware replacement of confidence-weighted release hints.

The ledger is exact accounting; it is not a finite-sample coverage guarantee.
All feedback paths in this pilot are simulated. Original v1 code is imported
without modification and is retained as an equivalence reference.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "physical_twin"))
import twin as original


@dataclass(frozen=True)
class Issued:
    issue_id: int
    issued_at: int
    lower: float
    upper: float


class HintLedger:
    """Store a whole contribution, not a probability delta with the newest beta."""

    def __init__(self, nominal):
        self.nominal = np.atleast_1d(np.asarray(nominal, dtype=float)).copy()
        if (not np.all(np.isfinite(self.nominal)) or np.any(self.nominal < 0)
                or self.nominal.sum() > 1):
            raise ValueError("invalid nominal event probabilities")
        self.z = np.zeros_like(self.nominal)
        self.issues, self.hints, self.stages, self.seen = {}, {}, {}, {}

    def issue(self, item):
        if item.issue_id in self.issues:
            raise ValueError("duplicate issue")
        if not np.isfinite([item.lower, item.upper]).all() or item.lower > item.upper:
            raise ValueError("invalid issued endpoints")
        self.issues[item.issue_id] = item
        self.hints[item.issue_id] = self.nominal.copy()
        self.stages[item.issue_id] = 0

    def replace(self, issue_id, event_id, stage, hint):
        if issue_id not in self.issues:
            raise KeyError("unknown issue")
        if not isinstance(stage, int) or stage < 1:
            raise ValueError("positive integer stage required")
        hint = np.atleast_1d(np.asarray(hint, dtype=float))
        if (hint.shape != self.nominal.shape or not np.isfinite(hint).all()
                or np.any(hint < 0) or hint.sum() > 1 + 1e-12):
            raise ValueError("invalid exclusive-event contribution")
        payload = (issue_id, stage, tuple(hint))
        if event_id in self.seen:
            if self.seen[event_id] != payload:
                raise ValueError("event-id conflict")
            return np.zeros_like(self.z)
        self.seen[event_id] = payload
        if stage <= self.stages[issue_id]:
            return np.zeros_like(self.z)
        delta = hint - self.hints[issue_id]
        self.z += delta
        self.hints[issue_id] = hint.copy()
        self.stages[issue_id] = stage
        return delta

    def accounting_error(self):
        expected = sum((v - self.nominal for v in self.hints.values()),
                       np.zeros_like(self.nominal))
        return float(np.max(np.abs(self.z - expected)))


def tail_probability(model, stage, revision, lower, upper, bias=0.0):
    if lower > upper:
        raise ValueError("reversed interval")
    coef, sigma = model.params[stage - 1]
    mean = coef[0] + coef[1] * revision + bias
    return np.clip(np.array([ndtr((lower - mean) / sigma),
                             ndtr((mean - upper) / sigma)]), 0, 1)


def tail_events(y, lower, upper):
    return np.array([float(y < lower), float(y > upper)])


def project_support(lower, upper, support_lower=None):
    if support_lower is None:
        return float(lower), float(upper)
    return float(max(lower, support_lower)), float(max(upper, support_lower))


def interval_score(y, lower, upper, alpha):
    return upper - lower + (2 / alpha) * (
        np.maximum(lower - y, 0) + np.maximum(y - upper, 0))


class MaturedTrust:
    """Constrained Brier-regression weight, fit on past matured predictions.

One beta is shared by the two exclusive tails, preserving their joint mass.
Adding a final outcome requires an explicit maturity timestamp. No scenario,
true future label, current conditional error, or test score enters beta().
"""

    def __init__(self, alpha, window=800, ridge=5.0):
        self.nominal = np.full(2, alpha / 2)
        self.history = {1: deque(maxlen=window), 2: deque(maxlen=window)}
        self.ridge = ridge

    def append(self, stage, p, e, matured_at, now):
        if matured_at > now:
            raise ValueError("final outcome is not available yet")
        p, e = np.asarray(p, dtype=float), np.asarray(e, dtype=float)
        if p.shape != (2,) or e.shape != (2,):
            raise ValueError("two tail events required")
        d, target = p - self.nominal, e - self.nominal
        # Include the interior category (1 - p_lower - p_upper), so this is
        # the actual three-category Brier objective used in diagnostics.
        numerator = d @ target + d.sum() * target.sum()
        denominator = d @ d + d.sum() ** 2
        self.history[stage].append((float(numerator), float(denominator)))

    def beta(self, stage):
        if not self.history[stage]:
            return 0.0
        a = np.asarray(self.history[stage])
        return float(np.clip(a[:, 0].sum() / (a[:, 1].sum() + self.ridge), 0, 1))

    def hint(self, stage, p):
        beta = self.beta(stage)
        return self.nominal + beta * (np.asarray(p) - self.nominal), beta


def initial_trust(cal, revisions, config, historical_bias):
    trust = MaturedTrust(config["alpha"], config["trust_window"], config["trust_ridge"])
    cut = max(30, int(len(cal) * config["trust_history_fit_fraction"]))
    if cut >= len(cal):
        raise ValueError("historical trust split requires held-out calibration rows")
    model = original.MaturedRiskModel(cal[:cut], revisions[:cut], config["risk_window"])
    lower = min(-config["minimum_half_width"], float(np.quantile(cal[:cut], config["alpha"] / 2)))
    upper = max(config["minimum_half_width"], float(np.quantile(cal[:cut], 1 - config["alpha"] / 2)))
    for i in range(cut, len(cal)):
        e = tail_events(cal[i], lower, upper)
        for stage in (1, 2):
            p = tail_probability(model, stage, revisions[i, stage - 1], lower, upper,
                                 historical_bias)
            trust.append(stage, p, e, matured_at=0, now=0)
    return trust


def bias_at(scenario, clock, n, config):
    if scenario == "biased_risk":
        return config["risk_bias"]
    if scenario == "abrupt_biased_risk" and clock >= int(config["shock_start_fraction"] * n):
        return config["risk_bias"]
    return 0.0


def run_stream(cal, cal_revisions, y, revisions, config, method, scenario,
               scale=1.0, centers=None, keep=False):
    alpha = config["alpha"]
    tails = method.startswith("tail_")
    support = method.endswith("_support") and centers is not None
    fixed = method.startswith("fixed_")
    wait = "_wait_" in method
    trusted = "_trust_" in method
    nominal = np.full(2, alpha / 2) if tails else np.array([alpha])
    eta = config["tail_eta"] if tails else config["shared_eta"]
    if "half_gain" in method:
        eta = config["shared_eta"]
    ledger = HintLedger(nominal)
    model = original.MaturedRiskModel(cal, cal_revisions, config["risk_window"])
    trust = initial_trust(cal, cal_revisions, config,
                          config["risk_bias"] if scenario == "biased_risk" else 0)
    initial_beta = [trust.beta(1), trust.beta(2)]
    n, floor = len(y), config["minimum_half_width"]
    left = max(floor, -float(np.quantile(cal, alpha / 2)))
    right = max(floor, float(np.quantile(cal, 1 - alpha / 2)))
    predictions = {}
    issue_rows, event_rows, beta_records = [], [], []
    half_floor = []
    max_error, max_mass = 0.0, 0.0
    for clock in range(n):
        for stage, lag in enumerate(config["release_lags"], 1):
            i = clock - lag
            if i < 0:
                continue
            interval = ledger.issues[i]
            if stage < 3:
                p = tail_probability(model, stage, revisions[i, stage - 1],
                                     interval.lower, interval.upper,
                                     bias_at(scenario, clock, n, config))
                predictions[(i, stage)] = p.copy()
                # Final events are deliberately not computed in this branch.
                if tails:
                    h, beta = trust.hint(stage, p) if trusted else (p, 1.0)
                else:
                    h, beta = np.array([p.sum()]), 1.0
                beta_records.append((clock, stage, beta))
                if fixed or wait:
                    h = nominal.copy()
                else:
                    ledger.replace(i, (i, stage), stage, h)
            else:
                e = tail_events(y[i], interval.lower, interval.upper)
                h = e if tails else np.array([e.sum()])
                beta = 1.0
                if not fixed:
                    ledger.replace(i, (i, stage), stage, h)
                # Trust is updated only when this target has matured.
                for early_stage in (1, 2):
                    if (i, early_stage) in predictions:
                        trust.append(early_stage, predictions.pop((i, early_stage)), e,
                                     matured_at=i + config["release_lags"][-1], now=clock)
                model.append_matured(y[i], revisions[i])
            max_mass = max(max_mass, float(h.sum()))
            if keep:
                event_rows.append({"clock": clock, "issue_id": i, "stage": stage,
                                   "beta": beta, "hint_lower": float(h[0]),
                                   "hint_upper": float(h[1]) if tails else None,
                                   "z_lower": float(ledger.z[0]),
                                   "z_upper": float(ledger.z[1]) if tails else None})
        if clock and clock % config["risk_refit_period"] == 0:
            model.fit()
        state = eta * ledger.z
        lc = float(state[0])
        rc = float(state[1] if tails else state[0])
        lower, upper = -max(floor, left + lc), max(floor, right + rc)
        half_floor.append(left + lc <= floor or right + rc <= floor)
        support_lower = -float(centers[clock]) / scale if support else None
        lower, upper = project_support(lower, upper, support_lower)
        ledger.issue(Issued(clock, clock, lower, upper))
        if keep:
            issue_rows.append({"issue_id": clock, "issued_at": clock,
                               "lower": lower, "upper": upper,
                               "center": float(centers[clock]) if centers is not None else 0.0,
                               "scale": scale, "support_projected": support})
        # Computing a full ledger sum every clock would be quadratic in n.
        if clock % 37 == 0 or clock == n - 1:
            max_error = max(max_error, ledger.accounting_error())

    lower = np.array([ledger.issues[i].lower for i in range(n)])
    upper = np.array([ledger.issues[i].upper for i in range(n)])
    e = np.column_stack([y < lower, y > upper]).astype(float)
    miss = e.sum(axis=1)
    score = interval_score(y, lower, upper, alpha) * scale
    coverage = 1 - miss
    rolling = np.convolve(coverage, np.ones(120) / 120, mode="valid")
    if len(y) < 120:
        rolling = np.array([coverage.mean()])
    betas = np.asarray(beta_records, dtype=float)
    stats = {"coverage": float(coverage.mean()), "lower_miss_rate": float(e[:, 0].mean()),
             "upper_miss_rate": float(e[:, 1].mean()),
             "coverage_error_abs": float(abs(miss.mean() - alpha)),
             "mean_width": float(np.mean(upper - lower) * scale),
             "mean_interval_score": float(score.mean()),
             "rolling_120_coverage_min": float(rolling.min()),
             "rolling_120_coverage_max": float(rolling.max()),
             "max_accounting_error": max_error,
             "max_hint_event_mass": max_mass,
             "half_width_floor_rate": float(np.mean(half_floor)),
             "initial_beta_first": initial_beta[0], "initial_beta_second": initial_beta[1],
             "final_beta_first": trust.beta(1), "final_beta_second": trust.beta(2),
             "effective_eta": eta, "n_test": n,
             "support_violation_rate": (float(np.mean(centers + lower * scale < -1e-10))
                                        if centers is not None else 0.0)}
    for stage in (1, 2):
        b = betas[betas[:, 1] == stage] if len(betas) else np.zeros((0, 3))
        stats[f"mean_beta_stage{stage}"] = float(b[:, 2].mean()) if len(b) else None
        before, after = b[b[:, 0] < n // 2], b[b[:, 0] >= n // 2]
        stats[f"mean_beta_stage{stage}_first_half"] = float(before[:, 2].mean()) if len(before) else None
        stats[f"mean_beta_stage{stage}_second_half"] = float(after[:, 2].mean()) if len(after) else None
    if not fixed:
        events = e if tails else miss[:, None]
        pending = [i for i in range(n) if ledger.stages[i] < 3]
        correction = sum((events[i] - ledger.hints[i] for i in pending),
                         np.zeros_like(nominal)) / n
        error = events.mean(axis=0) - nominal - ledger.z / n - correction
        stats["finite_identity_error"] = float(np.max(np.abs(error)))
        stats["pending_fraction"] = len(pending) / n
        stats["identity_bound_max"] = float(np.max(np.abs(ledger.z)) / n + len(pending) / n)
        for i in pending:
            ledger.replace(i, (i, 3), 3, events[i])
        stats["drained_accounting_error"] = ledger.accounting_error()
    else:
        stats.update(finite_identity_error=None, pending_fraction=None,
                     identity_bound_max=None, drained_accounting_error=None)
    return stats, issue_rows, event_rows


def common_reference_diagnostic(cal, cal_revisions, y, revisions, config,
                                scenario, scale=1.0, centers=None):
    """Score all risk models on the same fixed issued events, after maturity."""
    alpha, floor = config["alpha"], config["minimum_half_width"]
    lower0 = -max(floor, -float(np.quantile(cal, alpha / 2)))
    upper0 = max(floor, float(np.quantile(cal, 1 - alpha / 2)))
    model = original.MaturedRiskModel(cal, cal_revisions, config["risk_window"])
    trust = initial_trust(cal, cal_revisions, config,
                          config["risk_bias"] if scenario == "biased_risk" else 0)
    saved, values = {}, []
    n = len(y)
    for clock in range(n):
        for stage, lag in enumerate(config["release_lags"], 1):
            i = clock - lag
            if i < 0:
                continue
            lo, hi = project_support(lower0, upper0, -centers[i] / scale if centers is not None else None)
            if stage < 3:
                p = tail_probability(model, stage, revisions[i, stage - 1], lo, hi,
                                     bias_at(scenario, clock, n, config))
                h, beta = trust.hint(stage, p)
                saved[(i, stage)] = (p, h, beta)
            else:
                e = tail_events(y[i], lo, hi)
                e3 = np.r_[e, 1 - e.sum()]
                for early_stage in (1, 2):
                    p, h, beta = saved.pop((i, early_stage))
                    p3, h3 = np.r_[p, 1 - p.sum()], np.r_[h, 1 - h.sum()]
                    a3 = np.array([alpha / 2, alpha / 2, 1 - alpha])
                    values.append({"stage": early_stage, "issue_id": i,
                                   "raw_categorical_brier": float(np.sum((p3 - e3) ** 2)),
                                   "trusted_categorical_brier": float(np.sum((h3 - e3) ** 2)),
                                   "nominal_categorical_brier": float(np.sum((a3 - e3) ** 2)),
                                   "beta": beta})
                    trust.append(early_stage, p, e, i + config["release_lags"][-1], clock)
                model.append_matured(y[i], revisions[i])
        if clock and clock % config["risk_refit_period"] == 0:
            model.fit()
    return values
