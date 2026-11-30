"""Issued-decision gradients with delayed, idempotent hint replacement.

The shared v4 expert pool and posterior are reused read-only. This module
changes the mixture objective, not the expert data or the release schedule.
The finite ledger identities below are not a coverage or regret theorem.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("twin_v4_reference_v5", ROOT / "v4/twinresolve/methods.py")
v4 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v4
spec.loader.exec_module(v4)
v3, v2, original = v4.v3, v4.v2, v4.original


@dataclass(frozen=True)
class IssuedMixture:
    issue_id: int
    experts: np.ndarray
    weights: np.ndarray
    alpha: float
    lower: float
    upper: float

    @classmethod
    def freeze(cls, issue_id, experts, weights, alpha):
        b, w = np.asarray(experts, float).copy(), np.asarray(weights, float).copy()
        if b.ndim != 2 or b.shape[1] != 2 or w.shape != (len(b),):
            raise ValueError("expert endpoints and weight dimensions disagree")
        if (not np.isfinite(b).all() or not np.isfinite(w).all() or
                np.any(b[:, 0] > b[:, 1]) or np.any(w < 0) or
                abs(w.sum()-1.) > 1e-10 or not 0 < alpha < 1):
            raise ValueError("finite ordered intervals and simplex weights required")
        lo, hi = w@b
        b.setflags(write=False)
        w.setflags(write=False)
        return cls(int(issue_id), b, w, float(alpha), float(lo), float(hi))


def mixture_gradient(issue, y):
    """A subgradient at the actual issued weights, including boundary ties.

Strict inequalities choose the zero hinge derivative at a tie. This is a
valid subgradient; it need not be the stationary selection at an optimum.
"""
    lower, upper = issue.experts.T
    return upper-lower + (2/issue.alpha)*(lower*(y < issue.lower)-upper*(y > issue.upper))


def gradient_from_tails(issue, tails):
    ql, qu = np.asarray(tails, float)
    if (not np.isfinite([ql, qu]).all() or min(ql, qu) < -1e-12 or
            ql+qu > 1+1e-10):
        raise ValueError("two disjoint tail probabilities required")
    lower, upper = issue.experts.T
    return upper-lower+(2/issue.alpha)*(ql*lower-qu*upper)


def expected_mixture_gradient(issue, mean, sigma, support=None):
    lower, upper = issue.lower, issue.upper
    if support is not None:
        # A convex dot product can undershoot a shared boundary by a few ulps.
        # Stabilize the CDF argument only, never change the issued decision.
        tol = 64*np.finfo(float).eps*(1+abs(support)+max(abs(lower), abs(upper)))
        if min(lower, upper) < support-tol:
            raise ValueError("material issued support violation")
        lower, upper = max(lower, support), max(upper, support)
    tails = v3.gaussian_tail_probabilities(mean, sigma, lower, upper, support)
    return gradient_from_tails(issue, tails), tails


class SignedLedger:
    """Latest signed vector per issue, replaced once by each newer stage."""
    def __init__(self, dimensions):
        self.total = np.zeros(dimensions)
        self.current, self.stages, self.seen = {}, {}, {}

    def issue(self, issue_id):
        if issue_id in self.current:
            raise ValueError("duplicate issue")
        self.current[issue_id] = np.zeros_like(self.total)
        self.stages[issue_id] = 0

    def replace(self, issue_id, event_id, stage, contribution):
        c = np.asarray(contribution, float)
        if issue_id not in self.current or not 1 <= stage <= 4:
            raise ValueError("unknown issue or stage")
        if c.shape != self.total.shape or not np.isfinite(c).all():
            raise ValueError("finite signed vector required")
        payload = (issue_id, stage, tuple(c))
        if event_id in self.seen:
            if self.seen[event_id] != payload:
                raise ValueError("conflicting repeated delivery")
            return np.zeros_like(c)
        self.seen[event_id] = payload
        if stage <= self.stages[issue_id]:
            return np.zeros_like(c)
        delta = c-self.current[issue_id]
        self.total += delta
        self.current[issue_id], self.stages[issue_id] = c.copy(), stage
        return delta

    def error(self):
        return float(np.max(np.abs(self.total-sum(self.current.values(), np.zeros_like(self.total)))))


def mixture_specs(cfg):
    result = {}
    for eta in cfg["mixture_etas"]:
        tag = str(eta).replace(".", "p")
        for objective in ("score", "gradient"):
            for feedback in ("matured", "prior", "one", "joint"):
                result[f"{objective}_{feedback}_eta{tag}"] = dict(objective=objective, feedback=feedback, eta=eta)
    return result


def run_stream(cal, cal_releases, y, releases, cfg, scale=1., centers=None, keep=False):
    n, alpha = len(y), cfg["alpha"]
    expert_names = cfg["experts"]
    policies = {name: v3.Policy(name, cal, cfg) for name in expert_names}
    specs = mixture_specs(cfg)
    names = expert_names+["mix_uniform"]+list(specs)
    bounds = {name: np.empty((n, 2)) for name in names}
    frozen = {name: [] for name in specs}
    weights = {name: np.empty((n, len(expert_names))) for name in ["mix_uniform"]+list(specs)}
    ledgers = {name: SignedLedger(len(expert_names)) for name in specs}
    model = v4.FiltrationModel(cal, cal_releases, cfg["risk_window"])
    expert_model = original.MaturedRiskModel(cal, cal_releases, cfg["risk_window"])
    initial = policies[expert_names[0]]
    score_scale = max(1e-8, float(v2.interval_score(cal, -initial.left, initial.right, alpha).mean()))
    matured = 0
    hints, issue_rows, weight_rows, events = [], [], [], []
    observed_max_error = {name: 0. for name in specs}

    def support_at(i):
        return -float(centers[i])/scale if centers is not None else None

    def hint_at(name, i, stage):
        family = specs[name]["feedback"]
        if stage == 0 or family == "prior":
            mean, sigma = model.prior
        else:
            mean, sigma = model.predict(family, stage, releases[i])
        issue = frozen[name][i]
        if specs[name]["objective"] == "score":
            value = v3.expected_interval_score(mean, sigma, issue.experts[:, 0], issue.experts[:, 1], alpha, support_at(i))
            tails = (np.nan, np.nan)
        else:
            value, tails = expected_mixture_gradient(issue, mean, sigma, support_at(i))
        hints.append((name, i, stage, value.copy(), tuple(tails)))
        return value

    def replace(name, i, event, stage, value, clock):
        delta = ledgers[name].replace(i, event, stage, value)
        if keep and name in cfg["trace_methods"]:
            events.append(dict(clock=clock, issue_id=i, method=name, stage=stage,
                               issued_lower=frozen[name][i].lower, issued_upper=frozen[name][i].upper,
                               delta_l2=float(np.linalg.norm(delta)), contribution_sum=float(value.sum()),
                               ledger_error=ledgers[name].error()))

    for clock in range(n):
        for stage, lag in enumerate(cfg["release_lags"], 1):
            i = clock-lag
            if i < 0:
                continue
            if stage < 3:
                coef, sigma = expert_model.params[stage-1]
                mean = float(coef[0]+coef[1]*releases[i, stage-1])
                for policy in policies.values():
                    policy.early(i, stage, mean, sigma)
                for name, spec_i in specs.items():
                    if spec_i["feedback"] != "matured":
                        replace(name, i, (i, stage), stage+1, hint_at(name, i, stage), clock)
            else:
                # Only matured targets reach live state; retrospective metrics
                # are computed after every forecast has been issued.
                final_y = float(y[i])
                for policy in policies.values():
                    policy.final(i, final_y)
                for name, spec_i in specs.items():
                    issue = frozen[name][i]
                    value = (mixture_gradient(issue, final_y) if spec_i["objective"] == "gradient" else
                             v2.interval_score(final_y, issue.experts[:, 0], issue.experts[:, 1], alpha))
                    replace(name, i, (i, "final"), 4, value, clock)
                model.append(final_y, releases[i], i+lag, clock)
                expert_model.append_matured(final_y, releases[i])
                matured += 1
        if clock and clock % cfg["risk_refit_period"] == 0:
            model.fit()
            expert_model.fit()
        support = support_at(clock)
        for name, policy in policies.items():
            bounds[name][clock] = policy.issue(clock, support)
        b = np.array([bounds[name][clock] for name in expert_names])
        w = np.full(len(expert_names), 1/len(expert_names))
        bounds["mix_uniform"][clock], weights["mix_uniform"][clock] = w@b, w
        for name, spec_i in specs.items():
            ledger = ledgers[name]
            rate = spec_i["eta"]/np.sqrt(1+matured)
            w = softmax(-rate*(ledger.total-ledger.total.mean())/score_scale)
            issue = IssuedMixture.freeze(clock, b, w, alpha)
            frozen[name].append(issue)
            bounds[name][clock] = [issue.lower, issue.upper]
            weights[name][clock] = w
            ledger.issue(clock)
            if spec_i["feedback"] != "matured":
                replace(name, clock, (clock, "prior"), 1, hint_at(name, clock, 0), clock)
            if clock % 128 == 0:
                observed_max_error[name] = max(observed_max_error[name], ledger.error())
            if keep:
                weight_rows.append(dict(clock=clock, method=name, matured_count=matured,
                                        **{e: float(v) for e, v in zip(expert_names, w)}))
        if keep:
            for name in names:
                issue_rows.append(dict(issue_id=clock, issued_at=clock, method=name,
                                       lower=float(bounds[name][clock, 0]), upper=float(bounds[name][clock, 1]),
                                       scale=scale, center=float(centers[clock]) if centers is not None else 0.))

    # No subsequent mutation changes the frozen outputs.
    expert_scores = np.column_stack([v2.interval_score(y, bounds[e][:, 0], bounds[e][:, 1], alpha) for e in expert_names])
    final_vectors = {}
    for name, spec_i in specs.items():
        final_vectors[name] = (np.array([mixture_gradient(issue, y[i]) for i, issue in enumerate(frozen[name])])
                               if spec_i["objective"] == "gradient" else expert_scores)
    stage_stats = {}
    for name, i, stage, hint, tails in hints:
        target = final_vectors[name][i]
        error = hint-target
        centered = error-error.mean()
        record = stage_stats.setdefault((name, stage), [0., 0., 0., 0])
        record[0] += float(np.mean(error**2))
        record[1] += float(np.mean(centered**2))
        if specs[name]["objective"] == "gradient":
            actual = np.array([y[i] < frozen[name][i].lower, y[i] > frozen[name][i].upper], float)
            record[2] += float(np.mean((np.asarray(tails)-actual)**2))
        record[3] += 1
    stage_rows = [dict(method=name, objective=specs[name]["objective"], stage=stage,
                       hint_absolute_mse=a/cnt, hint_tangent_mse=c/cnt,
                       tail_probability_mse=(p/cnt if specs[name]["objective"] == "gradient" else np.nan),
                       n_hints=cnt)
                  for (name, stage), (a, c, p, cnt) in stage_stats.items()]
    rows = []
    for name in names:
        spec_i = specs.get(name, {})
        row = dict(method=name, objective=spec_i.get("objective", "expert" if name in policies else "fixed_weights"),
                   feedback=spec_i.get("feedback", "shared_pool"), eta=spec_i.get("eta", np.nan))
        row.update(v3._metrics(y, bounds[name], alpha, scale, centers))
        row.update(ledger_error=0., drained_ledger_error=0., policy_ledger_error=0.,
                   issued_interval_error=0., jensen_violation=0., posterior_fit_count=model.fit_count,
                   posterior_fit_rows=model.fit_rows, final_labels_used=matured,
                   score_scale=score_scale, n_hint_vectors=0, hint_tangent_mse=np.nan,
                   posterior_shared_across_mixture_arms=1, gradient_dimensions=len(expert_names))
        if name in policies:
            row["policy_ledger_error"] = policies[name].ledger.accounting_error()
        if name in weights:
            own = v2.interval_score(y, bounds[name][:, 0], bounds[name][:, 1], alpha)
            row["jensen_violation"] = float(max(0., np.max(own-(weights[name]*expert_scores).sum(axis=1))))
            row["mean_weight_entropy"] = float(-np.mean(np.sum(weights[name]*np.log(np.maximum(weights[name], 1e-300)), axis=1)))
        else:
            row["mean_weight_entropy"] = np.nan
        if name in specs:
            row["issued_interval_error"] = float(np.max(np.abs(bounds[name]-np.array([[i.lower, i.upper] for i in frozen[name]]))))
            ledger = ledgers[name]
            row["ledger_error"] = max(observed_max_error[name], ledger.error())
            for i in range(n):
                if ledger.stages[i] < 4:
                    ledger.replace(i, (i, "final"), 4, final_vectors[name][i])
            row["drained_ledger_error"] = float(np.max(np.abs(ledger.total-final_vectors[name].sum(axis=0))))
            stats = [r for r in stage_rows if r["method"] == name]
            count = sum(s["n_hints"] for s in stats)
            row["n_hint_vectors"] = count
            if count:
                row["hint_tangent_mse"] = sum(s["hint_tangent_mse"]*s["n_hints"] for s in stats)/count
        rows.append(row)
    effects = []
    for eta in cfg["mixture_etas"]:
        tag = str(eta).replace(".", "p")
        for family in ("matured", "prior", "one", "joint"):
            g, s = f"gradient_{family}_eta{tag}", f"score_{family}_eta{tag}"
            effects.append(dict(eta=eta, feedback=family,
                                mean_weight_l1=float(np.mean(np.sum(abs(weights[g]-weights[s]), axis=1))),
                                lower_endpoint_mae=float(np.mean(abs(bounds[g][:, 0]-bounds[s][:, 0]))*scale),
                                upper_endpoint_mae=float(np.mean(abs(bounds[g][:, 1]-bounds[s][:, 1]))*scale)))
    return rows, issue_rows, weight_rows, stage_rows, events, effects, bounds
