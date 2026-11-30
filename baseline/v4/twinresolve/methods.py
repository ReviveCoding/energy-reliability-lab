"""TwinResolve v4: information-matched score hints and feasibility diagnostics.

Preserves v3 immutable expert issuance and exact replacement. The joint risk
model is a working Gaussian model, not a true conditional distribution claim.
Projection guarantees refer only to a single feasible relative-score vector.
"""
from __future__ import annotations

from collections import deque
import importlib.util
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("twin_v3_reference_v4", ROOT / "v3/twinresolve/methods.py")
v3 = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v3
spec.loader.exec_module(v3)
v2, original = v3.v2, v3.original


class FiltrationModel:
    """Prior, latest-only and all-arrived regressions on identical matured rows.

Pseudoinverse least squares makes exact duplicate columns rank-safe, without
silently treating dependent releases as independent measurements.
"""
    def __init__(self, y, releases, window=800):
        self.y = deque(map(float, y), maxlen=window)
        self.r = deque((np.asarray(x, float).copy() for x in releases), maxlen=window)
        self.params = {}
        self.fit_count = 0
        self.fit_rows = 0
        self.fit()

    def append(self, y, releases, matured_at, clock):
        if matured_at > clock:
            raise ValueError("outcome has not matured")
        self.y.append(float(y))
        self.r.append(np.asarray(releases, float).copy())

    def fit(self):
        y, r = np.asarray(self.y), np.asarray(self.r)
        self.prior = (float(y.mean()), max(.03, float(y.std())))
        for key, cols in [("one1", [0]), ("one2", [1]), ("joint1", [0]), ("joint2", [0, 1])]:
            x = np.column_stack([np.ones(len(y)), r[:, cols]])
            coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=1e-12)
            sigma = max(.03, float(np.sqrt(np.mean((y-x@coef)**2))))
            self.params[key] = (coef, sigma, int(rank), cols)
        self.fit_count += 1
        self.fit_rows += len(y)

    def predict(self, family, stage, releases):
        if family == "prior":
            return self.prior
        if stage not in (1, 2):
            raise ValueError("only arrived release stages 1 and 2 are allowed")
        coef, sigma, _, cols = self.params[family+str(stage)]
        return float(np.r_[1., np.asarray(releases)[cols]] @ coef), sigma


class DelayedExpansion:
    """Empirical, widening-only calibration using matured base intervals.

No exchangeability or delayed-stream coverage theorem is assumed. Its inputs
are the base interval actually issued for each past outcome, not a refit.
"""
    def __init__(self, alpha, window=128, minimum=20):
        self.alpha, self.minimum = alpha, minimum
        self.scores = deque(maxlen=window)

    def append(self, base_bounds, y, matured_at, clock):
        if matured_at > clock:
            raise ValueError("premature calibration target")
        lo, hi = base_bounds
        self.scores.append(max(float(lo-y), float(y-hi), 0.))

    def expand(self, bounds, support=None):
        q = 0.
        if len(self.scores) >= self.minimum:
            a = np.sort(np.asarray(self.scores))
            k = min(len(a), int(np.ceil((len(a)+1)*(1-self.alpha))))
            q = float(a[k-1])
        lo, hi = float(bounds[0]-q), float(bounds[1]+q)
        if support is not None:
            lo, hi = max(lo, support), max(hi, support)
        return np.array([lo, hi]), q


def make_releases(cal, y, seed, cfg, scenario):
    rng = np.random.default_rng(seed)
    def sample(z):
        if scenario == "uninformative":
            return np.column_stack([rng.choice(cal, len(z)), rng.choice(cal, len(z))])
        eps = rng.normal(size=(len(z), 2))
        first = z+.15+.65*eps[:, 0]
        if scenario == "duplicate":
            return np.column_stack([first, first])
        if scenario == "correlated":
            second = z+.03+.45*(.9*eps[:, 0]+np.sqrt(1-.9**2)*eps[:, 1])
        else:
            second = z+.03+.2*eps[:, 1]
        return np.column_stack([first, second])
    cr, r = sample(cal), sample(y)
    if scenario == "release_bias_shift":
        r[int(len(y)*cfg["shock_fraction"]):] += cfg["release_bias"]
    return cr, r


def run_stream(cal, cal_releases, y, releases, cfg, scale=1., centers=None, keep=False):
    n, alpha = len(y), cfg["alpha"]
    experts = cfg["experts"]
    policies = {name: v3.Policy(name, cal, cfg) for name in experts}
    mix_names = cfg["mixtures"]
    calibrated = {base+"_calibrated": DelayedExpansion(alpha, cfg["calibration_window"], cfg["calibration_minimum"])
                  for base in cfg["calibration_bases"]}
    names = experts + mix_names + list(calibrated)
    bounds = {name: np.empty((n, 2)) for name in names}
    weights = {name: np.empty((n, len(experts))) for name in mix_names}
    ledgers = {name: v3.LossLedger(len(experts)) for name in mix_names if name != "mix_uniform"}
    model = FiltrationModel(cal, cal_releases, cfg["risk_window"])
    reference = original.MaturedRiskModel(cal, cal_releases, cfg["risk_window"])
    score_scale = max(1e-8, float(v2.interval_score(cal, -policies[experts[0]].left,
                                                  policies[experts[0]].right, alpha).mean()))
    matured = 0
    hint_records, issue_records, weight_records = [], [], []
    counts = {name: 0 for name in mix_names}
    expansion_sums = {name: 0. for name in calibrated}

    def support_at(i):
        return -float(centers[i])/scale if centers is not None else None

    def score_hint(name, i, stage):
        b = np.array([bounds[e][i] for e in experts])
        if name == "mix_v3_release_support":
            coef, sig = reference.params[stage-1]
            mu = float(coef[0]+coef[1]*releases[i, stage-1])
        else:
            family = "prior" if name == "mix_prior_support" else ("one" if name == "mix_one_support" else "joint")
            mu, sig = model.predict(family, stage, releases[i])
        support = None if name == "mix_joint_raw" else support_at(i)
        return v3.expected_interval_score(mu, sig, b[:, 0], b[:, 1], alpha, support)

    for clock in range(n):
        for stage, lag in enumerate(cfg["release_lags"], 1):
            i = clock-lag
            if i < 0:
                continue
            b = np.array([bounds[e][i] for e in experts])
            if stage < 3:
                # Keep the common expert pool exactly on the v3 release model.
                coef, sig = reference.params[stage-1]
                mu = float(coef[0]+coef[1]*releases[i, stage-1])
                for policy in policies.values():
                    policy.early(i, stage, mu, sig)
                for name, ledger in ledgers.items():
                    if name == "mix_matured":
                        continue
                    h = score_hint(name, i, stage)
                    ledger.replace(i, (i, stage), stage+1, h)
                    hint_records.append((name, i, stage, h.copy()))
                    counts[name] += 1
            else:
                # Final targets are only accessed here by live learners.
                final_y = float(y[i])
                for policy in policies.values():
                    policy.final(i, final_y)
                scores = v2.interval_score(final_y, b[:, 0], b[:, 1], alpha)
                for ledger in ledgers.values():
                    ledger.replace(i, (i, "final"), 4, scores)
                for name, calibrator in calibrated.items():
                    base = name.removesuffix("_calibrated")
                    calibrator.append(bounds[base][i], final_y, i+lag, clock)
                model.append(final_y, releases[i], i+lag, clock)
                reference.append_matured(final_y, releases[i])
                matured += 1
        if clock and clock % cfg["risk_refit_period"] == 0:
            model.fit()
            reference.fit()
        support = support_at(clock)
        for name, policy in policies.items():
            bounds[name][clock] = policy.issue(clock, support)
        b = np.array([bounds[e][clock] for e in experts])
        for name in mix_names:
            if name == "mix_uniform":
                w = np.full(len(experts), 1/len(experts))
            else:
                ledger = ledgers[name]
                rate = cfg["mixture_eta"]/np.sqrt(1+matured)
                w = softmax(-rate*(ledger.total-ledger.total.min())/score_scale)
                ledger.issue(clock)
            bounds[name][clock], weights[name][clock] = w@b, w
            # Before any release, these arms use the same matured-data prior.
            # The v3 reference deliberately retains its original zero pending hint.
            if name not in ("mix_uniform", "mix_matured", "mix_v3_release_support"):
                mu, sig = model.prior
                h = v3.expected_interval_score(mu, sig, b[:, 0], b[:, 1], alpha,
                                              None if name == "mix_joint_raw" else support)
                ledgers[name].replace(clock, (clock, "prior"), 1, h)
                hint_records.append((name, clock, 0, h.copy()))
                counts[name] += 1
            if keep:
                weight_records.append({"clock": clock, "method": name, "matured_count": matured,
                                       **{e: float(v) for e, v in zip(experts, w)}})
        for name, calibrator in calibrated.items():
            base = name.removesuffix("_calibrated")
            expanded, q = calibrator.expand(bounds[base][clock], support)
            bounds[name][clock] = expanded
            expansion_sums[name] += q
        if keep:
            for name in names:
                lo, hi = bounds[name][clock]
                issue_records.append({"issue_id": clock, "issued_at": clock, "method": name,
                                      "lower": lo, "upper": hi, "scale": scale,
                                      "center": float(centers[clock]) if centers is not None else 0.})

    # Retrospective diagnostics are computed after all intervals are frozen.
    expert_scores = np.column_stack([v2.interval_score(y, bounds[e][:, 0], bounds[e][:, 1], alpha) for e in experts])
    hint_stats = {name: [0., 0., 0] for name in mix_names}
    stage_stats = {}
    for name, i, stage, h in hint_records:
        truth = expert_scores[i]
        err = float(np.mean((h-truth)**2))
        rel = float(np.mean(((h-h[0])-(truth-truth[0]))**2))
        hint_stats[name][0] += err
        hint_stats[name][1] += rel
        hint_stats[name][2] += 1
        key = (name, stage)
        s = stage_stats.setdefault(key, [0., 0., 0])
        s[0] += err
        s[1] += rel
        s[2] += 1
    rows = []
    for name in names:
        row = {"method": name} | v3._metrics(y, bounds[name], alpha, scale, centers)
        row.update(loss_ledger_error=0., drained_loss_error=0., hint_ledger_error=0., drained_hint_error=0.,
                   finite_identity_error=0., known_lower_violations=0, jensen_violation=0.,
                   hint_absolute_mse=0., hint_relative_mse=0., n_score_forecasts=counts.get(name, 0),
                   mean_extra_expansion=expansion_sums.get(name, 0.)/n*scale,
                   posterior_fit_count=model.fit_count, posterior_fit_rows=model.fit_rows,
                   final_labels_used=max(0, n-cfg["release_lags"][-1]),
                   final_labels_total=n, score_scale=score_scale)
        if name in policies:
            p = policies[name]
            row["hint_ledger_error"] = p.ledger.accounting_error()
            row["known_lower_violations"] = p.known_violations
            if not p.fixed:
                e = np.column_stack([y < bounds[name][:, 0], y > bounds[name][:, 1]]).astype(float)
                actual = e if p.tails else e.sum(axis=1, keepdims=True)
                pending = [i for i in range(n) if p.ledger.stages[i] < 4]
                correction = sum((actual[i]-p.ledger.hints[i] for i in pending), np.zeros_like(p.nominal))/n
                row["finite_identity_error"] = float(np.max(np.abs(actual.mean(axis=0)-p.nominal-p.ledger.z/n-correction)))
                for i in pending:
                    p.final(i, float(y[i]))
                row["drained_hint_error"] = p.ledger.accounting_error()
        if name in mix_names:
            mix_scores = v2.interval_score(y, bounds[name][:, 0], bounds[name][:, 1], alpha)
            row["jensen_violation"] = float(max(0., np.max(mix_scores-(weights[name]*expert_scores).sum(axis=1))))
            a, r, cnt = hint_stats[name]
            row["hint_absolute_mse"] = a/max(1, cnt)
            row["hint_relative_mse"] = r/max(1, cnt)
            if name in ledgers:
                ledger = ledgers[name]
                row["loss_ledger_error"] = ledger.error()
                for i in range(n):
                    if ledger.stages[i] < 4:
                        ledger.replace(i, (i, "final"), 4, expert_scores[i])
                row["drained_loss_error"] = float(np.max(np.abs(ledger.total-expert_scores.sum(axis=0))))
        rows.append(row)
    stages = [{"method": name, "stage": stage, "hint_absolute_mse": a/nobs,
               "hint_relative_mse": r/nobs, "n_hints": nobs}
              for (name, stage), (a, r, nobs) in stage_stats.items()]
    return rows, issue_records, weight_records, stages, bounds


def relative_score_vertices(intervals, alpha, lower=-np.inf, upper=np.inf):
    """Finite hull of relative scores on a deterministic physical outcome set.

All intervals must share alpha. Equal tail slopes cancel in score differences,
so the two unbounded rays contribute only their constant endpoint vectors.
"""
    b = np.asarray(intervals, float)
    if np.ndim(alpha) != 0 or not 0 < alpha < 1:
        raise ValueError("one common alpha is required")
    if lower > upper or not np.isfinite(b).all() or np.any(b[:, 0] > b[:, 1]):
        raise ValueError("invalid feasible domain or intervals")
    points = list(b[(b >= lower) & (b <= upper)].ravel())
    points += [float(lower) if np.isfinite(lower) else float(b.min()-1)]
    points += [float(upper) if np.isfinite(upper) else float(b.max()+1)]
    points = np.unique(points)
    scores = v2.interval_score(points[:, None], b[None, :, 0], b[None, :, 1], alpha)
    return np.unique(np.round(scores-scores[:, [0]], 13), axis=0)


def project_hull(hint, vertices):
    """Euclidean projection onto a finite convex hull; numerical residual logged."""
    h, v = np.asarray(hint, float), np.asarray(vertices, float)
    if len(v) == 1:
        return v[0].copy(), 0.
    def objective(w):
        d = w@v-h
        return .5*float(d@d)
    def jac(w):
        return v@(w@v-h)
    result = minimize(objective, np.full(len(v), 1/len(v)), jac=jac, method="SLSQP",
                      bounds=[(0., 1.)]*len(v),
                      constraints={"type": "eq", "fun": lambda w: w.sum()-1,
                                   "jac": lambda w: np.ones_like(w)},
                      options={"ftol": 1e-12, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"projection failed: {result.message}")
    w = np.maximum(result.x, 0.)
    w /= w.sum()
    projected = w@v
    # KKT: <v-p,h-p> <= 0 for every vertex at an exact projection.
    residual = float(max(0., np.max((v-projected)@(h-projected))))
    return projected, residual


def projection_pilot(seed, cfg):
    rng = np.random.default_rng(990000+seed)
    rows = []
    alpha = cfg["alpha"]
    for i in range(cfg["projection_issues"]):
        center = rng.uniform(.4, 2., 6)
        b = np.column_stack([np.maximum(0., center-rng.uniform(.2, 1., 6)),
                             center+rng.uniform(.2, 1.2, 6)])
        truth_y = float(rng.lognormal(.2, .6))
        mean = truth_y+rng.normal(0, .9)
        raw = v3.expected_interval_score(mean, .9, b[:, 0], b[:, 1], alpha)
        support = v3.expected_interval_score(mean, .9, b[:, 0], b[:, 1], alpha, 0.)
        direct = raw+rng.normal(0, .7, len(raw))
        truth = v2.interval_score(truth_y, b[:, 0], b[:, 1], alpha)
        truth -= truth[0]
        for domain in ("global_nonnegative", "deterministic_quantized_meter"):
            lo, hi = (0., np.inf) if domain == "global_nonnegative" else (np.floor(truth_y/.5)*.5, np.floor(truth_y/.5)*.5+.5)
            vertices = relative_score_vertices(b, alpha, lo, hi)
            for family, scores in [("raw_gaussian", raw), ("support_gaussian", support), ("perturbed_per_expert", direct)]:
                h = scores-scores[0]
                p, kkt = project_hull(h, vertices)
                before = float(np.sum((h-truth)**2))
                after = float(np.sum((p-truth)**2))
                movement = float(np.sum((p-h)**2))
                rows.append({"seed": seed, "issue_id": i, "domain": domain, "hint_family": family,
                             "error_squared_before": before, "error_squared_after": after,
                             "projection_movement_squared": movement,
                             "pythagorean_residual": after+movement-before,
                             "kkt_residual": kkt, "vertices": len(vertices),
                             "extra_measurement": int(domain == "deterministic_quantized_meter")})
    return rows
