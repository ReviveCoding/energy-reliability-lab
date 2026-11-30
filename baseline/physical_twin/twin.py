"""Revision-aware interval control with immutable issuance and replacement.

No conformal coverage theorem is claimed. The exact result implemented here is
an accounting identity for constant-eta, unprojected internal feedback. All
release paths are simulated, including when target energy values are measured.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor


@dataclass(frozen=True)
class IssuedInterval:
    issue_id: int
    issued_at: int
    lower: float
    upper: float


class ReplacementLedger:
    def __init__(self, alpha=0.2, eta=0.06):
        self.alpha, self.eta, self.state = float(alpha), float(eta), 0.0
        self.issues, self.p, self.last_stage, self.seen = {}, {}, {}, {}

    def issue(self, item):
        if item.issue_id in self.issues:
            raise ValueError("duplicate issue_id")
        if item.lower > item.upper:
            raise ValueError("reversed interval")
        self.issues[item.issue_id] = item
        self.p[item.issue_id] = self.alpha
        self.last_stage[item.issue_id] = 0

    def replace(self, issue_id, event_id, stage, probability):
        if issue_id not in self.issues:
            raise KeyError("unknown issue_id")
        if not isinstance(stage,int) or stage < 1:
            raise ValueError("stage must be a positive integer")
        if event_id in self.seen:
            if self.seen[event_id] != (issue_id,stage,probability):
                raise ValueError("conflicting payload for an existing event_id")
            return 0.0
        if not 0 <= probability <= 1:
            raise ValueError("risk must be in [0,1]")
        self.seen[event_id] = (issue_id,stage,probability)
        if stage <= self.last_stage[issue_id]:
            return 0.0
        delta = self.eta * (probability - self.p[issue_id])
        self.state += delta
        self.p[issue_id], self.last_stage[issue_id] = float(probability), int(stage)
        return delta

    def accounting_error(self):
        return self.state - self.eta * sum(p-self.alpha for p in self.p.values())


class MaturedRiskModel:
    """Gaussian ridge regression; appended targets must have actually matured."""
    def __init__(self, y, revisions, window=800):
        self.y = list(np.asarray(y, dtype=float))
        self.revisions = [list(np.asarray(revisions[:, k], dtype=float)) for k in range(2)]
        self.window = window
        self.params = []
        self.fit()

    def append_matured(self, final_y, revisions):
        self.y.append(float(final_y))
        for k in range(2):
            self.revisions[k].append(float(revisions[k]))

    def fit(self):
        y = np.asarray(self.y[-self.window:])
        self.params = []
        for k in range(2):
            values = np.asarray(self.revisions[k][-self.window:])
            x = np.column_stack([np.ones(len(values)), values])
            coef = np.linalg.solve(x.T@x + np.diag([1e-8,1e-3]), x.T@y)
            sigma = max(0.03, float(np.sqrt(np.mean((y-x@coef)**2))))
            self.params.append((coef, sigma))

    def risk(self, stage, value, lower, upper, bias=0.0):
        coef, sigma = self.params[stage-1]
        mean = coef[0] + coef[1] * value + bias
        return float(np.clip(ndtr((lower-mean)/sigma) + 1-ndtr((upper-mean)/sigma), 0, 1))


def simulated_revisions(y, rng, config):
    first = y + 0.15 + rng.normal(0, config["first_revision_noise_std"], len(y))
    second = y + 0.03 + rng.normal(0, config["second_revision_noise_std"], len(y))
    return np.column_stack([first, second])


def run_stream(cal_y, cal_releases, test_y, releases, config, scenario, method,
               scale=1.0, actual_center=None, keep_ledger=False):
    alpha, eta = config["alpha"], config["eta_normalized_units"]
    base_left = max(config["minimum_width"], -float(np.quantile(cal_y, alpha/2)))
    base_right = max(config["minimum_width"], float(np.quantile(cal_y, 1-alpha/2)))
    ledger = ReplacementLedger(alpha, eta)
    risk_model = MaturedRiskModel(cal_y, cal_releases, config["risk_window"])
    state = 0.0
    n = len(test_y)
    issuance, events, brier = [], [], []
    max_accounting_error = 0.0
    last_matured_appended = -1
    for clock in range(n):
        # A release at clock is processed before issuing this clock's interval.
        for stage, lag in enumerate(config["release_lags"], 1):
            i = clock-lag
            if i < 0:
                continue
            interval = ledger.issues[i]
            # Retrospective scoring only until maturity. The earlier stages use
            # p from the published revision, never e, for the controller update.
            e = float(test_y[i] < interval.lower or test_y[i] > interval.upper)
            if stage < 3:
                p = risk_model.risk(stage, releases[i,stage-1], interval.lower,
                                    interval.upper, 0.8 if scenario == "biased_risk" else 0.0)
                brier.append((p-e)**2)
            else:
                p = e
            before = state
            if method == "replacement":
                ledger.replace(i, (i,stage), stage, p)
                state = ledger.state
            elif method == "wait_maturity" and stage == 3:
                ledger.replace(i, (i,stage), stage, p)
                state = ledger.state
            elif method == "first_release_as_truth" and stage == 1:
                e_first = float(releases[i,0] < interval.lower or releases[i,0] > interval.upper)
                state += eta*(e_first-alpha)
            elif method == "optimistic_without_replacement":
                state += eta*(p-alpha)
            if keep_ledger:
                events.append(dict(clock=clock, issue_id=i, stage=stage,
                                   risk=p, state_before=before, state_after=state,
                                   interval_lower=interval.lower, interval_upper=interval.upper))
        mature_i = clock-config["maturity_lag"]
        if mature_i >= 0:
            risk_model.append_matured(test_y[mature_i], releases[mature_i])
            last_matured_appended = mature_i
        if clock and clock % config["risk_refit_period"] == 0:
            risk_model.fit()
        lower = -max(config["minimum_width"], base_left+state)
        upper = max(config["minimum_width"], base_right+state)
        item = IssuedInterval(clock, clock, lower, upper)
        ledger.issue(item)
        issuance.append(item)
        if method in ("replacement", "wait_maturity"):
            max_accounting_error = max(max_accounting_error, abs(ledger.accounting_error()))
    lower, upper = np.array([i.lower for i in issuance]), np.array([i.upper for i in issuance])
    miss = (test_y < lower)|(test_y > upper)
    width = upper-lower
    score = width + 2/alpha * (np.maximum(lower-test_y,0) + np.maximum(test_y-upper,0))
    pending = [i for i in range(n) if ledger.last_stage[i] < 3]
    identity_rhs = float("nan")
    identity_error = float("nan")
    pending_fraction = float("nan")
    pending_bound = float("nan")
    if method in ("replacement", "wait_maturity"):
        correction = sum(float(miss[i])-ledger.p[i] for i in pending)/n
        identity_rhs = state/(eta*n) + correction
        identity_error = abs(float(miss.mean()-alpha)-identity_rhs)
        pending_fraction = len(pending)/n
        pending_bound = abs(state)/(eta*n) + pending_fraction
    results = {
        "coverage": float(1-miss.mean()),
        "coverage_error_abs": float(abs(miss.mean()-alpha)),
        "mean_width": float(np.mean(width)*scale),
        "mean_interval_score": float(np.mean(score)*scale),
        "risk_brier": float(np.mean(brier)),
        "state_before_drain": float(state),
        "finite_identity_error": float(identity_error),
        "max_accounting_error": float(max_accounting_error),
        "pending_fraction": float(pending_fraction),
        "coverage_gap_bound": float(pending_bound),
        "n_test": int(n),
        "n_initial_calibration": int(len(cal_y)),
        "last_matured_index_used": int(last_matured_appended),
        "width_floor_rate": float(np.mean((np.isclose(-lower,config["minimum_width"]))|
                                            np.isclose(upper,config["minimum_width"]))),
    }
    if actual_center is not None:
        results["negative_energy_lower_rate"] = float(np.mean(actual_center + lower*scale < 0))
    if keep_ledger:
        out = []
        for i,item in enumerate(issuance):
            out.append(dict(issue_id=i, issued_at=item.issued_at, lower=item.lower,
                            upper=item.upper, final_target_for_evaluation=float(test_y[i]),
                            maturity_at=i+config["maturity_lag"], final_miss=int(miss[i])))
    else:
        out=[]
    # Drain maturity exactly once per issue, solely to verify endpoint accounting.
    if method in ("replacement", "wait_maturity"):
        for i in pending:
            ledger.replace(i,(i,3),3,float(miss[i]))
        results["drained_accounting_error"] = float(abs(ledger.state - eta*sum(miss.astype(float)-alpha)))
    else:
        results["drained_accounting_error"] = float("nan")
    return results, out, events


def synthetic_track(seed, maturity_gap=24):
    rng = np.random.default_rng(33000+seed)
    n_cal, n_test = 1000, 1600
    n = n_cal+maturity_gap+n_test
    residual = np.zeros(n)
    for t in range(n):
        amp = 0.55 + 0.45*((t//240)%2)
        shift = 0.25*np.sin(t/70) + (0.35 if t>n_cal+800 else 0)
        residual[t] = 0.55*(residual[t-1] if t else 0) + shift*0.45 + rng.normal(0,amp)
    scale = float(np.std(residual[:n_cal]))
    normalized = residual/scale
    return normalized[:n_cal], normalized[n_cal+maturity_gap:], 1.0, None


def uci_track(path):
    frame = pd.read_csv(path)
    time = pd.to_datetime(frame["date"])
    y = frame["Appliances"].to_numpy(dtype=float)
    light = frame["lights"].to_numpy(dtype=float)
    indoor = [c for c in frame if (c.startswith("T") and c[1:].isdigit()) or
              (c.startswith("RH_") and c[3:].isdigit())]
    indoor = [c for c in indoor if c != "T6" and c != "RH_6"]
    # T6/RH_6 are outside-facing sensors; excluded along with airport weather.
    indoor_values = frame[indoor].to_numpy(dtype=float)
    xs, targets, origins, ends = [], [], [], []
    for origin in range(144, len(frame)-5, 6):
        previous = y[origin-144:origin]
        hour = time.iloc[origin].hour + time.iloc[origin].minute/60
        weekday = time.iloc[origin].dayofweek
        row = [y[origin-k] for k in (1,2,3,6,12,24,72,144)]
        row += [previous[-6:].sum(), previous[-12:].sum(), previous[-24:].sum(),
                previous.mean(), previous.std(), light[origin-1],
                np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7)]
        row += list(indoor_values[origin-1])
        xs.append(row)
        targets.append(float(y[origin:origin+6].sum()))
        origins.append(origin)
        ends.append(origin+5)
    x, target = np.asarray(xs), np.asarray(targets)
    train_end, test_start = int(len(x)*0.5), int(len(x)*0.7)
    cal_stop = test_start-24
    assert ends[train_end-1] < origins[train_end]
    assert ends[cal_stop-1] < origins[test_start]
    model = HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,
             l2_regularization=1, learning_rate=0.08, random_state=0)
    model.fit(x[:train_end],target[:train_end])
    calibration_pred = model.predict(x[train_end:cal_stop])
    test_pred = model.predict(x[test_start:])
    cal_error = target[train_end:cal_stop]-calibration_pred
    bias = float(np.median(cal_error))
    scale = max(1e-8,float(np.std(cal_error)))
    cal = (cal_error-bias)/scale
    test = (target[test_start:]-test_pred-bias)/scale
    metadata = {
        "source_rows":len(frame), "supervised_origins":len(x),
        "feature_count":x.shape[1], "training_origins":train_end,
        "calibration_origins":len(cal), "maturity_purge_origins":24,
        "test_origins":len(test), "target":"next-hour appliance energy in Wh",
        "train_first_time":str(time.iloc[origins[0]]),
        "train_last_target_time":str(time.iloc[ends[train_end-1]]),
        "calibration_first_time":str(time.iloc[origins[train_end]]),
        "calibration_last_target_time":str(time.iloc[ends[cal_stop-1]]),
        "test_first_time":str(time.iloc[origins[test_start]]),
        "test_last_target_time":str(time.iloc[ends[-1]]),
        "timezone":"unspecified in source",
        "calibration_residual_sd_wh":scale,
        "calibration_bias_correction_wh":bias,
        "base_test_mae_wh":float(np.mean(np.abs(test_pred+bias-target[test_start:]))),
        "base_uncorrected_test_mae_wh":float(np.mean(np.abs(test_pred-target[test_start:]))),
        "base_model":"fixed HistGradientBoostingRegressor; fitted only on first chronological block",
        "airport_weather_used":False,
        "release_paths":"entirely synthetic; target readings measured",
    }
    predictions=pd.DataFrame({"origin_row":np.asarray(origins)[test_start:],
        "origin_time":[str(time.iloc[i]) for i in np.asarray(origins)[test_start:]],
        "target_wh":target[test_start:],"center_wh":test_pred+bias,
        "standardized_residual":test})
    return cal,test,scale,test_pred+bias,metadata,predictions


def run_twin(config, uci_path=None):
    rows, issuance_rows, event_rows = [], [], []
    tc = config["twin"]
    uci = uci_track(uci_path) if uci_path else None
    for seed in config["seed_list"]:
        data = {"synthetic_dynamics":synthetic_track(seed,tc["maturity_lag"])}
        if uci:
            data["uci_energy_with_simulated_releases"] = uci[:4]
        for track,(cal,y,scale,centers) in data.items():
            rng = np.random.default_rng(61000+seed+(1000 if track.startswith("uci") else 0))
            cal_releases = simulated_revisions(cal,rng,tc)
            releases = simulated_revisions(y,rng,tc)
            for scenario in tc["scenarios"]:
                for method in tc["methods"]:
                    keep=seed==0
                    stats,issues,events = run_stream(cal,cal_releases,y,releases,tc,
                        scenario,method,scale,centers,keep)
                    key=dict(seed=seed,track=track,scenario=scenario,method=method)
                    rows.append(dict(**key,**stats))
                    if keep:
                        issuance_rows.extend(dict(**key,**r) for r in issues)
                        event_rows.extend(dict(**key,**r) for r in events)
    return rows,issuance_rows,event_rows,uci[4] if uci else {},uci[5] if uci else None


def mechanism_checks():
    ledger=ReplacementLedger(alpha=0.2,eta=0.06)
    issue=IssuedInterval(0,0,-1,1)
    ledger.issue(issue)
    ledger.replace(0,"first",1,0.6)
    first_state=ledger.state
    ledger.replace(0,"first",1,0.6)
    duplicate_error=abs(ledger.state-first_state)
    ledger.replace(0,"second",2,0.35)
    ledger.replace(0,"mature",3,1.0)
    ledger.replace(0,"late-stale",1,0.01)
    reverse=ReplacementLedger(alpha=0.2,eta=0.06)
    reverse.issue(issue)
    reverse.replace(0,"mature",3,1.0)
    reverse.replace(0,"first",1,0.6)
    reverse.replace(0,"second",2,0.35)
    return {"duplicate_state_error":duplicate_error,
            "maturity_telescope_error":abs(ledger.state-0.06*(1-0.2)),
            "reordered_final_state_error":abs(reverse.state-ledger.state),
            "immutable_interval":ledger.issues[0]==issue,
            "accounting_error":abs(ledger.accounting_error())}
