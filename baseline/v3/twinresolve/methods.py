"""Deterministic partial resolution and replacement of final-score forecasts.

All support and timing rules are explicit. Exact ledgers are accounting results,
not coverage or regret guarantees. Policies are independent on a common stream.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtr, log_ndtr, erfcx, softmax

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("twin_v2_reference", ROOT / "v2/twinresolve/methods.py")
v2 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = v2
_spec.loader.exec_module(v2)
original = v2.original


def _mills(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = np.sqrt(2 / np.pi) / erfcx(z[positive] / np.sqrt(2))
    out[~positive] = np.exp(-z[~positive] ** 2 / 2 - np.log(2*np.pi)/2 - log_ndtr(-z[~positive]))
    return out


def gaussian_tail_probabilities(mean, sigma, lower, upper, support_lower=None):
    """Tail probabilities, optionally conditional on Y >= support_lower."""
    lower, upper = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    if sigma <= 0 or np.any(lower > upper):
        raise ValueError("positive sigma and ordered interval required")
    zl, zu = (lower-mean)/sigma, (upper-mean)/sigma
    if support_lower is None:
        p = np.stack([ndtr(zl), ndtr(-zu)], axis=-1)
    else:
        a = float(support_lower)
        if np.any(lower < a) or np.any(upper < a):
            raise ValueError("issued endpoints must respect declared support")
        log_z = log_ndtr((mean-a)/sigma)
        lower_p = -np.expm1(np.minimum(0, log_ndtr(-zl)-log_z))
        upper_p = np.exp(np.minimum(0, log_ndtr(-zu)-log_z))
        lower_p = np.where(lower <= a, 0.0, lower_p)
        p = np.stack([lower_p, upper_p], axis=-1)
    return np.clip(p, 0, 1)


def expected_interval_score(mean, sigma, lower, upper, alpha, support_lower=None):
    """Gaussian or lower-truncated Gaussian expectation of the final score."""
    lower, upper = np.broadcast_arrays(np.asarray(lower, float), np.asarray(upper, float))
    if sigma <= 0 or np.any(lower > upper) or not 0 < alpha < 1:
        raise ValueError("invalid distribution or interval")
    zl, zu = (lower-mean)/sigma, (upper-mean)/sigma
    phi_l = np.exp(-zl*zl/2) / np.sqrt(2*np.pi)
    phi_u = np.exp(-zu*zu/2) / np.sqrt(2*np.pi)
    if support_lower is None:
        put = (lower-mean)*ndtr(zl) + sigma*phi_l
        call = (mean-upper)*ndtr(-zu) + sigma*phi_u
    else:
        a = float(support_lower)
        if np.any(lower < a) or np.any(upper < a):
            raise ValueError("issued endpoints must respect declared support")
        za = (a-mean)/sigma
        log_z = log_ndtr(-za)
        ratio_l = np.exp(np.minimum(0, log_ndtr(-zl)-log_z))
        ratio_u = np.exp(np.minimum(0, log_ndtr(-zu)-log_z))
        put = sigma*(zl*(-np.expm1(np.minimum(0, log_ndtr(-zl)-log_z)))
                     + ratio_l*_mills(zl) - _mills(za))
        put = np.where(lower <= a, 0.0, np.maximum(put, 0.0))
        call = sigma*ratio_u*(_mills(zu)-zu)
    return upper-lower + (2/alpha)*(np.maximum(put, 0) + np.maximum(call, 0))


class LossLedger:
    """Cumulative latest loss contributions, with idempotent replacement."""
    def __init__(self, dimensions):
        self.total = np.zeros(dimensions)
        self.current, self.stages, self.seen = {}, {}, {}

    def issue(self, issue_id):
        if issue_id in self.current:
            raise ValueError("duplicate issue")
        self.current[issue_id] = np.zeros_like(self.total)
        self.stages[issue_id] = 0

    def replace(self, issue_id, event_id, stage, contribution):
        c = np.asarray(contribution, dtype=float)
        if issue_id not in self.current or stage < 1:
            raise ValueError("unknown issue or stage")
        if c.shape != self.total.shape or not np.isfinite(c).all() or np.any(c < 0):
            raise ValueError("nonnegative finite loss vector required")
        payload = (issue_id, stage, tuple(c))
        if event_id in self.seen:
            if self.seen[event_id] != payload:
                raise ValueError("conflicting event delivery")
            return np.zeros_like(c)
        self.seen[event_id] = payload
        if stage <= self.stages[issue_id]:
            return np.zeros_like(c)
        delta = c-self.current[issue_id]
        self.total += delta
        self.current[issue_id] = c.copy()
        self.stages[issue_id] = stage
        return delta

    def error(self):
        return float(np.max(np.abs(self.total-sum(self.current.values(), np.zeros_like(self.total)))))


class Policy:
    def __init__(self, name, cal, cfg):
        self.name, self.cfg = name, cfg
        self.tails = name.startswith("tail_")
        self.fixed = name.startswith("fixed_")
        self.wait = "_wait_" in name
        self.known = "_known_" in name or "_both_" in name
        self.truncated = "_truncated_" in name or "_both_" in name
        self.nominal = np.full(2, cfg["alpha"]/2) if self.tails else np.array([cfg["alpha"]])
        self.ledger = v2.HintLedger(self.nominal)
        self.eta = cfg["tail_eta"] if self.tails else cfg["shared_eta"]
        if "_half_" in name:
            self.eta = cfg["shared_eta"]
        self.floor = cfg["minimum_half_width"]
        self.left = max(self.floor, -float(np.quantile(cal, cfg["alpha"]/2)))
        self.right = max(self.floor, float(np.quantile(cal, 1-cfg["alpha"]/2)))
        self.known_lower = {}
        self.supports = {}
        self.max_error = 0.0
        self.known_violations = 0

    def issue(self, i, support):
        state = self.eta*self.ledger.z
        lo = -max(self.floor, self.left+state[0])
        hi = max(self.floor, self.right+state[-1])
        lo, hi = v2.project_support(lo, hi, support)
        item = v2.Issued(i, i, lo, hi)
        self.ledger.issue(item)
        self.supports[i] = support
        self.known_lower[i] = self.known and support is not None and lo <= support
        if self.known_lower[i]:
            h = self.nominal.copy()
            h[0] = 0.0
            # Stage 1 is reserved for deterministic knowledge at issuance.
            self.ledger.replace(i, (i, "support"), 1, h)
        return lo, hi

    def early(self, i, stage, mean, sigma):
        interval = self.ledger.issues[i]
        p = gaussian_tail_probabilities(mean, sigma, interval.lower, interval.upper,
                                        self.supports[i] if self.truncated else None)
        if self.tails:
            h = p.copy()
            if self.known_lower[i]:
                h[0] = 0.0
        else:
            h = np.array([p.sum()])
        if not self.fixed and not self.wait:
            self.ledger.replace(i, (i, stage), stage+1, h)
        if self.known_lower[i] and self.ledger.hints[i][0] != 0:
            self.known_violations += 1
        return h

    def final(self, i, y):
        item = self.ledger.issues[i]
        e = v2.tail_events(y, item.lower, item.upper)
        if self.known_lower[i] and e[0] != 0:
            raise ValueError("observed outcome contradicts declared support")
        if not self.fixed:
            self.ledger.replace(i, (i, "final"), 4, e if self.tails else np.array([e.sum()]))


def _metrics(y, bounds, alpha, scale, centers):
    lower, upper = bounds[:, 0], bounds[:, 1]
    e = np.column_stack([y < lower, y > upper])
    cov = 1-e.sum(axis=1)
    rolling = np.convolve(cov, np.ones(120)/120, mode="valid") if len(y) >= 120 else [cov.mean()]
    return {"coverage": float(cov.mean()), "lower_miss_rate": float(e[:, 0].mean()),
            "upper_miss_rate": float(e[:, 1].mean()),
            "coverage_error_abs": float(abs(e.sum(axis=1).mean()-alpha)),
            "mean_width": float((upper-lower).mean()*scale),
            "mean_interval_score": float(v2.interval_score(y, lower, upper, alpha).mean()*scale),
            "rolling_120_coverage_min": float(np.min(rolling)),
            "rolling_120_coverage_max": float(np.max(rolling)),
            "support_violation_rate": float(np.mean(centers+scale*lower < -1e-10)) if centers is not None else 0.0,
            "lower_at_support_rate": float(np.mean(np.abs(centers+scale*lower) < 1e-10)) if centers is not None else 0.0,
            "n_test": len(y)}


def run_stream(cal, cal_revisions, y, revisions, cfg, scenario, scale=1.0, centers=None, keep=False):
    n = len(y)
    policies = {name: Policy(name, cal, cfg) for name in cfg["policy_methods"]}
    experts = cfg["mixture_experts"]
    loss_ledgers = {name: LossLedger(len(experts)) for name in cfg["mixture_methods"] if name != "mix_uniform"}
    names = list(policies)+cfg["mixture_methods"]
    intervals = {name: np.zeros((n, 2)) for name in names}
    model = original.MaturedRiskModel(cal, cal_revisions, cfg["risk_window"])
    lo0, hi0 = -policies[experts[0]].left, policies[experts[0]].right
    score_scale = max(1e-8, float(v2.interval_score(cal, lo0, hi0, cfg["alpha"]).mean()))
    matured = 0
    max_loss_error, max_jensen_error = 0.0, 0.0
    traces, weight_rows, events = [], [], []
    # Stored issuing weights allow an after-the-fact convexity check only.
    saved_weights = {name: np.zeros((n, len(experts))) for name in cfg["mixture_methods"]}
    for clock in range(n):
        for stage, lag in enumerate(cfg["release_lags"], 1):
            i = clock-lag
            if i < 0:
                continue
            bounds = np.array([intervals[name][i] for name in experts])
            support = -float(centers[i])/scale if centers is not None else None
            if stage < 3:
                coef, sigma = model.params[stage-1]
                mean = float(coef[0]+coef[1]*revisions[i, stage-1]+v2.bias_at(scenario, clock, n, cfg))
                for name, policy in policies.items():
                    h = policy.early(i, stage, mean, sigma)
                    if keep and name == "tail_both_support":
                        events.append({"clock": clock, "issue_id": i, "stage": stage,
                                       "hint_lower": float(h[0]), "hint_upper": float(h[1]),
                                       "known_lower": policy.known_lower[i]})
                raw_score = expected_interval_score(mean, sigma, bounds[:, 0], bounds[:, 1], cfg["alpha"])
                support_score = expected_interval_score(mean, sigma, bounds[:, 0], bounds[:, 1], cfg["alpha"], support)
                loss_ledgers["mix_revision_raw"].replace(i, (i, stage), stage, raw_score)
                loss_ledgers["mix_revision_support"].replace(i, (i, stage), stage, support_score)
            else:
                # This is the only branch that exposes final targets to learners.
                final_y = float(y[i])
                for policy in policies.values():
                    policy.final(i, final_y)
                final_score = v2.interval_score(final_y, bounds[:, 0], bounds[:, 1], cfg["alpha"])
                for ledger in loss_ledgers.values():
                    ledger.replace(i, (i, "final"), 3, final_score)
                matured += 1
                model.append_matured(final_y, revisions[i])
        if clock and clock % cfg["risk_refit_period"] == 0:
            model.fit()
        support = -float(centers[clock])/scale if centers is not None else None
        for name, policy in policies.items():
            intervals[name][clock] = policy.issue(clock, support)
        bounds = np.array([intervals[name][clock] for name in experts])
        for name in cfg["mixture_methods"]:
            if name == "mix_uniform":
                weights = np.full(len(experts), 1/len(experts))
            else:
                ledger = loss_ledgers[name]
                rate = cfg["mixture_eta"] / np.sqrt(1+matured)
                relative_loss = (ledger.total-ledger.total.min()) / score_scale
                weights = softmax(-rate*relative_loss)
                ledger.issue(clock)
            intervals[name][clock] = weights @ bounds
            saved_weights[name][clock] = weights
            if keep:
                weight_rows.append({"clock": clock, "method": name, "matured_count": matured,
                                    **{expert: float(w) for expert, w in zip(experts, weights)}})
        if keep:
            for name in names:
                lo, hi = intervals[name][clock]
                traces.append({"issue_id": clock, "issued_at": clock, "method": name,
                               "lower": lo, "upper": hi, "scale": scale,
                               "center": float(centers[clock]) if centers is not None else 0.0})
        if clock % 37 == 0 or clock == n-1:
            for policy in policies.values():
                policy.max_error = max(policy.max_error, policy.ledger.accounting_error())
            max_loss_error = max(max_loss_error, *(ledger.error() for ledger in loss_ledgers.values()))

    rows = []
    expert_scores = np.column_stack([v2.interval_score(y, intervals[name][:, 0], intervals[name][:, 1], cfg["alpha"])
                                    for name in experts])
    for name in names:
        row = {"method": name} | _metrics(y, intervals[name], cfg["alpha"], scale, centers)
        row.update(hint_ledger_error=0.0, finite_identity_error=0.0, drained_hint_error=0.0,
                   loss_ledger_error=0.0, drained_loss_error=0.0, known_lower_violations=0,
                   jensen_violation=0.0, score_scale=score_scale)
        if name in policies:
            policy = policies[name]
            row["hint_ledger_error"] = policy.max_error
            row["known_lower_violations"] = policy.known_violations
            if not policy.fixed:
                e = np.column_stack([y < intervals[name][:, 0], y > intervals[name][:, 1]]).astype(float)
                actual = e if policy.tails else e.sum(axis=1, keepdims=True)
                pending = [i for i in range(n) if policy.ledger.stages[i] < 4]
                correction = sum((actual[i]-policy.ledger.hints[i] for i in pending), np.zeros_like(policy.nominal))/n
                row["finite_identity_error"] = float(np.max(np.abs(actual.mean(axis=0)-policy.nominal-policy.ledger.z/n-correction)))
                for i in pending:
                    policy.final(i, float(y[i]))
                row["drained_hint_error"] = policy.ledger.accounting_error()
        else:
            mixed_score = v2.interval_score(y, intervals[name][:, 0], intervals[name][:, 1], cfg["alpha"])
            row["jensen_violation"] = float(max(0, np.max(mixed_score-(saved_weights[name]*expert_scores).sum(axis=1))))
            if name in loss_ledgers:
                ledger = loss_ledgers[name]
                row["loss_ledger_error"] = max_loss_error
                # Draining verifies accounting; no resulting weight is evaluated.
                for i in range(n):
                    if ledger.stages[i] < 3:
                        ledger.replace(i, (i, "final"), 3, expert_scores[i])
                row["drained_loss_error"] = float(np.max(np.abs(ledger.total-expert_scores.sum(axis=0))))
        rows.append(row)
    return rows, traces, weight_rows, events


def nonnegative_track(seed, cfg):
    """New lognormal target mechanism; Gaussian risk is deliberately approximate."""
    rng = np.random.default_rng(880000+seed)
    n_cal, n_test = cfg["nonnegative_calibration_n"], cfg["nonnegative_test_n"]
    gap = cfg["release_lags"][-1]
    n = n_cal+gap+n_test
    t = np.arange(n)
    center = np.exp(0.3+0.5*np.sin(t/73))
    latent = np.zeros(n)
    for i in range(n):
        latent[i] = 0.5*(latent[i-1] if i else 0) + rng.normal(0, 0.6)
    target = center*np.exp(latent-0.24)
    residual = target-center
    scale = float(np.std(residual[:n_cal]))
    # Use normalized physical units for comparability within this synthetic track.
    return residual[:n_cal]/scale, residual[n_cal+gap:]/scale, 1.0, center[n_cal+gap:]/scale


def make_revisions(cal, y, rng, cfg, scenario):
    if scenario == "uninformative_releases":
        cr = np.column_stack([rng.choice(cal, len(cal)), rng.choice(cal, len(cal))])
        rev = np.column_stack([rng.choice(cal, len(y)), rng.choice(cal, len(y))])
        return cr, rev
    return original.simulated_revisions(cal, rng, cfg), original.simulated_revisions(y, rng, cfg)
