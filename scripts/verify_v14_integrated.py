#!/usr/bin/env python3
"""Read-only integration audit of the 18 prespecified v14 primary contrasts.

This is a separate statistical implementation. It imports no project runtime,
project verifier, fitted model, or experiment generator and never reruns an
experiment. Inputs are saved seed/cell loss tables, reports, locks and byte
manifests. The only files this program writes are its JSON and CSV under
artifacts/v14/integration. Default success requires all five completed projects.

Verification plan: check the 762 frozen files and all 160 registered seeds;
check each project's source/parameter lock, final receipt and full manifest;
rebuild seed means from the lowest-level saved loss table; independently compute
n=16 paired t intervals/tests, exact sign tests and the seven locked Holm
families (3+2+3+3+3+2+2 contrasts); compare JSON, CSV and saved paired values.
No algorithm, practical margin, comparison family or promotion decision is
selected by this script. --allow-incomplete is only for integration staging:
the report remains INCOMPLETE and passed=false when any project is missing.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
import sys
sys.dont_write_bytecode = True
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import platform
import traceback

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts/v14"
OUT = ART / "integration"
JSON_OUT = OUT / "INTEGRATED_VERIFICATION.json"
CSV_OUT = OUT / "primary_comparisons.csv"
PROJECTS = {
    "device": ("DeviceGuard-Sense", "deviceguard_sense", 3),
    "market": ("MarketForge-QTR-Energy", "marketforge_qtr_energy", 2),
    "signal": ("SignalForge-QX-Acquire", "signalforge_qx_acquire", 9),
    "physical": ("PhysicalTwin-Audit", "physicaltwin_audit", 2),
    "twin": ("TwinResolve-Interval", "twinresolve_interval", 2),
}
REQUIRED = {
    "device": ["artifacts/v14/device/protocol_lock.json", "artifacts/v14/device/selected_parameters.json",
        "artifacts/v14/device/final/RUN_START.json", "artifacts/v14/device/final/COMPLETION.json",
        "artifacts/v14/device/final/per_seed.csv", "artifacts/v14/device/final/comparisons.csv",
        "artifacts/v14/device/final/independent_verification.json"],
    "market": ["v14/market/pre_final_lock.json", "v14/market/selected_parameters.json",
        "v14/market/protocol.json", "artifacts/v14/market/final/final_run_started.json",
        "artifacts/v14/market/final/completion.json", "artifacts/v14/market/final/per_seed.csv",
        "artifacts/v14/market/final/primary_comparisons.csv", "artifacts/v14/market/final/primary_paired_seed_rows.csv",
        "artifacts/v14/market/final/independent_verification.json"],
    "signal": ["v14/signal/LOCK.json", "v14/signal/protocol.json", "artifacts/v14/signal/selection.json",
        "artifacts/v14/signal/FINAL_STARTED.json", "artifacts/v14/signal/FINAL_COMPLETED.json",
        "artifacts/v14/signal/final/GENERATION.json", "artifacts/v14/signal/final/rows.csv",
        "artifacts/v14/signal/final/per_seed.csv", "artifacts/v14/signal/final/comparisons.csv",
        "artifacts/v14/signal/final/independent_verification.json"],
    "physical": ["artifacts/v14/physical/protocol_lock.json", "artifacts/v14/physical/selected_parameters.json",
        "v14/physical/protocol.json", "artifacts/v14/physical/final_run_started.json",
        "artifacts/v14/physical/final/RUN.json", "artifacts/v14/physical/final/per_seed.csv",
        "artifacts/v14/physical/final/primary_per_seed.csv", "artifacts/v14/physical/final/primary_comparisons.csv",
        "artifacts/v14/physical/final/INDEPENDENT_VERIFICATION.json"],
    "twin": ["artifacts/v14/twin/protocol_lock.json", "artifacts/v14/twin/selected_parameters.json",
        "artifacts/v14/twin/final/RUN_START.json", "artifacts/v14/twin/final/COMPLETION.json",
        "artifacts/v14/twin/final/per_seed.csv", "artifacts/v14/twin/final/comparisons.csv",
        "artifacts/v14/twin/final/independent_verification.json"],
}
for _project in PROJECTS:
    REQUIRED[_project].append(f"artifacts/v14/{_project}/ARTIFACT_MANIFEST.json")


class AuditError(RuntimeError):
    pass


def require(condition, message):
    if not bool(condition):
        raise AuditError(message)


class Inputs:
    def __init__(self):
        self.digests = {}
        self.stat_before = {}

    def path(self, name, base=ROOT):
        name = str(name).replace("\\", "/")
        p = (base / name).resolve()
        require(p.is_relative_to(ROOT), f"Manifest path escapes repository: {name}")
        return p

    def sha(self, path):
        p = Path(path).resolve()
        require(p.is_file(), f"Missing input file: {p}")
        if p not in self.digests:
            before = p.stat()
            h = hashlib.sha256()
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            after = p.stat()
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                    f"Input changed while hashing: {p}")
            self.digests[p] = h.hexdigest()
            self.stat_before[p] = (after.st_size, after.st_mtime_ns)
        return self.digests[p]

    def json(self, path):
        self.sha(path)
        return json.loads(Path(path).read_text(encoding="utf-8"))

    def frame(self, path):
        self.sha(path)
        return pd.read_csv(path, keep_default_na=False)

    def mapping(self, mapping, base=ROOT):
        require(isinstance(mapping, dict) and bool(mapping), "Empty or invalid hash mapping")
        for name, digest in mapping.items():
            p = self.path(name, base)
            require(self.sha(p) == digest, f"SHA256 mismatch: {p.relative_to(ROOT)}")
        return len(mapping)

    def unchanged(self):
        changed = []
        for p, before in self.stat_before.items():
            try:
                s = p.stat()
                if before != (s.st_size, s.st_mtime_ns):
                    changed.append(str(p.relative_to(ROOT)))
            except FileNotFoundError:
                changed.append(str(p.relative_to(ROOT)))
        require(not changed, f"Inputs changed during independent verification: {changed[:8]}")


def same_number(actual, saved, label, probability=False):
    require(saved is not None and saved != "", f"Missing saved value: {label}")
    a, b = float(actual), float(saved)
    require(np.isfinite(a) and np.isfinite(b), f"Nonfinite comparison value: {label}")
    if probability:
        atol, rtol = (1e-300, 1e-7) if max(abs(a), abs(b)) < 1e-12 else (1e-13, 1e-8)
    else:
        atol, rtol = 2e-12, 5e-11
    require(np.isclose(a, b, atol=atol, rtol=rtol),
            f"Recomputed value mismatch for {label}: {a:.17g} versus {b:.17g}")


def holm(pvalues):
    p = np.asarray(pvalues, float)
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid Holm p values")
    order = np.argsort(p, kind="stable")
    result = np.empty(len(p))
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return result.tolist()


def paired(project, scope, metric, family, name, means, candidate, reference, seeds,
           tie_tolerance=1e-12, zero_tolerance=1e-14, practical=None):
    require(set(means.index) == set(seeds) and len(means) == 16, f"{project}/{scope}: seed set is not exactly the registered 16")
    p = means.loc[seeds, [candidate, reference]].astype(float)
    require(np.isfinite(p.to_numpy()).all(), f"{project}/{scope}: incomplete paired seed means")
    a, b = p[candidate].to_numpy(), p[reference].to_numpy()
    d = a - b
    mean = float(d.mean())
    se = float(np.std(d, ddof=1) / np.sqrt(16))
    t_statistic = float(mean / se) if se > 0 else (0. if mean == 0 else None)
    if np.max(np.abs(d)) <= zero_tolerance:
        probability = 1.
    elif se == 0:
        probability = 0.
    else:
        probability = float(2 * stats.t.sf(abs(mean / se), 15))
    radius = float(stats.t.ppf(.975, 15) * se)
    wins, losses = int((d < -tie_tolerance).sum()), int((d > tie_tolerance).sum())
    sign = float(stats.binomtest(wins, wins + losses, .5, alternative="two-sided").pvalue) if wins + losses else 1.
    result = dict(project=project, scope=scope, metric=metric, family=family, comparison=name,
        candidate=candidate, reference=reference, n=16, candidate_mean=float(a.mean()), reference_mean=float(b.mean()),
        difference=mean, relative_change_fraction=mean / float(b.mean()), ci95_low=mean - radius,
        ci95_high=mean + radius, paired_standard_error=se, t_statistic=t_statistic,
        degrees_of_freedom=15, t_p=probability, sign_p=sign, wins=wins, ties=16 - wins - losses, losses=losses,
        tie_tolerance=tie_tolerance, numerical_zero_tolerance=zero_tolerance,
        paired_values=[dict(seed=int(s), candidate=float(x), reference=float(y), difference=float(x-y))
                       for s, x, y in zip(seeds, a, b)],
        statistical_unit="registered seed after averaging the declared internal cells")
    if practical is not None:
        fraction, upper_quantile = practical
        gap = a - (1 - fraction) * b
        result["practical_improvement_fraction"] = fraction
        result["practical_simultaneous_upper"] = float(gap.mean() + stats.t.ppf(upper_quantile, 15) * stats.sem(gap))
    return result


def finish_family(rows):
    for family in sorted({r["family"] for r in rows}):
        members = [r for r in rows if r["family"] == family]
        for r, tp, sp in zip(members, holm([r["t_p"] for r in members]), holm([r["sign_p"] for r in members])):
            r.update(holm_p=tp, sign_holm_diagnostic=sp, family_size=len(members))


def compare_saved(row, saved, fields, label):
    for actual_key, saved_key in fields.items():
        require(saved_key in saved, f"{label}: missing field {saved_key}")
        same_number(row[actual_key], saved[saved_key], f"{label}/{saved_key}",
                    probability=actual_key in {"t_p", "sign_p", "holm_p", "sign_holm_diagnostic"})
    if "paired_values" in saved:
        pairs = saved["paired_values"]
        require(len(pairs) == 16 and len({int(p["seed"]) for p in pairs}) == 16, f"{label}: invalid saved paired rows")
        by_seed = {int(p["seed"]): p for p in pairs}
        for p in row["paired_values"]:
            require(p["seed"] in by_seed, f"{label}: paired seed omitted")
            for key in ("candidate", "reference"):
                same_number(p[key], by_seed[p["seed"]][key], f"{label}/seed={p['seed']}/{key}")
    row["saved_report_validated"] = True


BASE_FIELDS = {"n": "n", "candidate_mean": "candidate_mean", "reference_mean": "reference_mean",
    "difference": "difference", "ci95_low": "ci_low", "ci95_high": "ci_high", "t_p": "t_p",
    "sign_p": "sign_p", "holm_p": "holm_p", "wins": "wins", "ties": "ties", "losses": "losses"}


def cube(frame, seeds, columns, levels, metric, label):
    require(set(frame.seed) == set(seeds), f"{label}: registered seeds incomplete")
    grain = ["seed"] + columns
    require(not frame.duplicated(grain).any(), f"{label}: duplicate statistical cells")
    expected = set(itertools.product(*levels))
    for seed in seeds:
        actual = set(frame.loc[frame.seed == seed, columns].itertuples(index=False, name=None))
        require(actual == expected, f"{label}: declared cells incomplete at seed {seed}")
    require(np.isfinite(frame[metric].astype(float)).all(), f"{label}: nonfinite original losses")


def one_saved(frame, **match):
    keep = pd.Series(True, index=frame.index)
    for key, value in match.items():
        keep &= frame[key] == value
    require(int(keep.sum()) == 1, f"Saved comparison is missing or duplicated: {match}")
    return frame.loc[keep].iloc[0].to_dict()


def statistical_audit(inputs, project, seeds):
    out = ART / project / "final"
    report_path = out / ("INDEPENDENT_VERIFICATION.json" if project == "physical" else "independent_verification.json")
    report = inputs.json(report_path)
    raw_path = out / ("rows.csv" if project == "signal" else "per_seed.csv")
    raw = inputs.frame(raw_path)
    rows = []
    saved_pairs = None
    if project == "device":
        selected = inputs.json(ART / project / "selected_parameters.json")["selected_process_rate"]
        data = raw[(~raw.policy.str.startswith("mpv_")) | (raw.process_rate == selected)]
        require(set(data.response_type) == {"homogeneous", "heterogeneous", "null"}, "Device response types changed")
        require((data.budget_per_case == .5).all() and (data.price == .02).all(), "Device primary budget/price changed")
        metric = "total_objective_mse_plus_price"
        np.testing.assert_allclose(data[metric], data.mse_mean + .02 * data.total_actual_cost / data.decision_cases,
                                   rtol=0, atol=1e-12)
        data = data[data.response_type == "heterogeneous"]
        refs = ["anchor_monitor_horizon", "sensitivity_optional", "none"]
        methods = ["mpv_safe"] + refs
        data = data[data.policy.isin(methods)]
        cube(data, seeds, ["condition", "policy"], [["ar1", "seasonal", "regime_shift", "post_sentinel_shift", "after_current_audit_shift"], methods], metric, project)
        means = data.groupby(["seed", "policy"])[metric].mean().unstack()
        for ref in refs:
            rows.append(paired(project, "five_condition_macro", metric, "device/primary3", "safe_vs_" + ref + "_macro", means, "mpv_safe", ref, seeds))
        fields = BASE_FIELDS | {"relative_change_fraction": "relative_change"}
        saved = [r for r in report["comparisons"] if r["family"] == "primary"]
        compare_csv = inputs.frame(out / "comparisons.csv")
        match_keys = ["name"]
        row_key = lambda r: dict(name=r["comparison"])
    elif project == "market":
        protocol = inputs.json(ROOT / "v14/market/protocol.json")
        selected = inputs.json(ROOT / "v14/market/selected_parameters.json")["selected_candidate"]
        sites = protocol["external"]["sites_reserved"]
        require(len(sites) == 2, "Market external site count changed")
        metric = "primary_loss"
        methods = ["selected_policy", "v11_input", "residual_endpoint", selected]
        data = raw[raw.method.isin(methods)]
        cube(data, seeds, ["domain", "method"], [sites, methods], metric, project)
        alias = data.pivot(index=["seed", "domain"], columns="method", values=metric)
        np.testing.assert_array_equal(alias.selected_policy, alias[selected])
        means = data.groupby(["seed", "method"])[metric].mean().unstack()
        for ref in ("v11_input", "residual_endpoint"):
            rows.append(paired(project, "two_external_sites", metric, "market/primary2", "selected_vs_" + ref, means,
                               "selected_policy", ref, seeds, tie_tolerance=0., zero_tolerance=0.))
        fields = BASE_FIELDS | {"difference": "mean_difference", "ci95_low": "ci95_low", "ci95_high": "ci95_high",
                                "t_p": "paired_t_p", "sign_p": "exact_sign_p"}
        saved = report["primary"]
        compare_csv = inputs.frame(out / "primary_comparisons.csv")
        saved_pairs = inputs.frame(out / "primary_paired_seed_rows.csv")
        match_keys = ["candidate", "reference"]
        row_key = lambda r: dict(candidate=r["candidate"], reference=r["reference"])
    elif project == "signal":
        protocol = inputs.json(ROOT / "v14/signal/protocol.json")
        metric = "objective"
        methods = ["voi_safe", "v12", "fixed_certified", "fixed_supervised"]
        data = raw[raw.method.isin(methods)]
        worlds = ["stable", "prior_shift", "same_events_law_shift", "partial_law_shift", "combined_prior_law_shift"]
        cube(data, seeds, ["operator", "scenario", "delay", "method"],
             [protocol["sentinel"]["operators"], worlds, [0, 24, 96], methods], metric, project)
        np.testing.assert_allclose(data.objective, data.episode_average_log_loss + data.label_cost, atol=1e-12, rtol=0)
        means_all = data.groupby(["seed", "delay", "method"])[metric].mean()
        preaggregated = inputs.frame(out / "per_seed.csv").set_index(["seed", "delay", "method"])
        for key, value in means_all.items():
            same_number(value, preaggregated.loc[key, metric], f"Signal preaggregated seed mean {key}")
        for delay in (0, 24, 96):
            means = means_all.xs(delay, level="delay").unstack()
            for ref in methods[1:]:
                row = paired(project, f"delay_{delay}", metric, f"signal/delay{delay}_primary3", "safe_vs_" + ref,
                             means, "voi_safe", ref, seeds)
                row["delay"] = delay
                rows.append(row)
        fields = BASE_FIELDS
        saved = report["comparisons"]
        compare_csv = inputs.frame(out / "comparisons.csv")
        match_keys = ["delay", "candidate", "reference"]
        row_key = lambda r: {k: r[k] for k in match_keys}
    elif project == "physical":
        protocol = inputs.json(ROOT / "v14/physical/protocol.json")
        metric = "response_mae_kwh"
        for contract, modes in protocol["primary_contracts"].items():
            data = raw[(raw.contract == contract) & raw.noise_mode.isin(modes) & raw.method.isin(["safe", "v12_gray7"])]
            cube(data, seeds, ["mechanism", "cell", "noise_mode", "method"],
                 [list(protocol["mechanisms"]), protocol["cells"], modes, ["safe", "v12_gray7"]], metric, project + "/" + contract)
            require((data.n_observed_pairs == 144).all(), "Physical primary budget is not 144")
            means = data.groupby(["seed", "method"])[metric].mean().unstack()
            row = paired(project, contract, metric, "physical/primary2", "safe_vs_v12_gray7_" + contract,
                         means, "safe", "v12_gray7", seeds, zero_tolerance=0., practical=(.01, 1 - .05 / 2))
            row["contract"] = contract
            rows.append(row)
        fields = BASE_FIELDS | {"ci95_low": "ci95_low", "ci95_high": "ci95_high", "t_p": "p_t",
                                "sign_p": "p_sign", "holm_p": "p_t_holm", "sign_holm_diagnostic": "p_sign_holm",
                                "practical_simultaneous_upper": "practical_simultaneous95_high"}
        saved = report["primary"]
        compare_csv = inputs.frame(out / "primary_comparisons.csv")
        saved_pairs = inputs.frame(out / "primary_per_seed.csv")
        match_keys = ["contract"]
        row_key = lambda r: dict(contract=r["contract"])
    else:
        selected = inputs.json(ART / "twin/selected_parameters.json")["selected_method"]
        metric = "mean_interval_score"
        for track, conditions in {"controlled": ["rho_0", "rho_0.8", "rho_0.95"],
                                  "external": ["DE_KN_residential5", "DE_KN_residential6"]}.items():
            data = raw[(raw.track == track) & raw.method.isin([selected, "latent_direct"])]
            cube(data, seeds, ["condition", "scenario", "method"],
                 [conditions, ["independent", "release_bias_shift"], [selected, "latent_direct"]], metric, project + "/" + track)
            require((data.n_observed.astype(float) > 0).all(), f"Twin {track}: required full-score cell lacks outcomes")
            require((data.n_calendar_origins == (600 if track == "controlled" else 8760)).all(), "Twin native calendar length changed")
            np.testing.assert_allclose(data[metric], data.mean_width + data.lower_tail_penalty + data.upper_tail_penalty,
                                       atol=1e-11, rtol=1e-11)
            means = data.groupby(["seed", "method"])[metric].mean().unstack()
            row = paired(project, track, metric, "twin/primary2", "selected_vs_direct_" + track,
                         means, selected, "latent_direct", seeds, practical=(.005, 1 - .05 / (2 * 2)))
            row["track"] = track
            rows.append(row)
        fields = BASE_FIELDS | {"ci95_low": "pointwise_ci_low", "ci95_high": "pointwise_ci_high",
                                "sign_p": "exact_sign_p", "relative_change_fraction": "relative_change",
                                "practical_simultaneous_upper": "practical_simultaneous_upper"}
        saved = [r for r in report["comparisons"] if r["family"] == "primary"]
        compare_csv = inputs.frame(out / "comparisons.csv")
        match_keys = ["name"]
        row_key = lambda r: dict(name=r["comparison"])
    finish_family(rows)
    require(len(saved) == PROJECTS[project][2], f"{project}: saved primary family size changed")
    for row in rows:
        match = row_key(row)
        matches = [r for r in saved if all(r[k] == value for k, value in match.items())]
        require(len(matches) == 1, f"{project}: missing saved primary JSON comparison {match}")
        saved_row = matches[0]
        compare_saved(row, saved_row, fields, project + "/json/" + row["comparison"])
        compare_saved(row, one_saved(compare_csv, **match), fields, project + "/csv/" + row["comparison"])
        if project == "market":
            same_number(-row["relative_change_fraction"], saved_row["improvement_fraction"], "Market relative improvement")
            threshold = .005 if row["reference"] == "v11_input" else -.001
            require(bool(saved_row["practical_pass"]) == (-row["relative_change_fraction"] >= threshold), "Market practical gate changed")
        if project == "physical":
            same_number(100 * row["relative_change_fraction"], saved_row["relative_change_percent"], "Physical relative change")
        if saved_pairs is not None:
            subset = saved_pairs
            for key, value in match.items():
                if key in subset and not (project == "physical" and key in ("candidate", "reference")):
                    subset = subset[subset[key] == value]
            require(len(subset) == 16 and set(subset.seed) == set(seeds), f"{project}: saved pair CSV has wrong seed set")
            table = subset.set_index("seed")
            for p in row["paired_values"]:
                for key in ("candidate", "reference"):
                    column = key + "_loss" if project == "market" else key
                    same_number(p[key], table.loc[p["seed"], column], f"{project}/paired/{key}/{p['seed']}")
                same_number(p["difference"], table.loc[p["seed"], "difference"], f"{project}/paired/difference/{p['seed']}")
    return dict(status="VERIFIED", raw_table=str(raw_path.relative_to(ROOT)), raw_rows=len(raw),
        comparisons=rows, primary_contrasts=len(rows), saved_decision=report.get("decision", report.get("promotion")),
        saved_promotion_gates=report.get("gates", report.get("promotion")),
        current_audit_scope="seed-level primary statistics and saved-report consistency; no scientific rerun",
        external_independent_households=2 if project in {"market", "twin"} else 0,
        external_inference_scope=("16 computational/release seeds conditional on two fixed sites, not 16 households; sites shared across Market and Twin"
                                  if project in {"market", "twin"} else "controlled simulator evidence"))


def artifact_manifest(inputs, project):
    base = ART / project
    path = base / "ARTIFACT_MANIFEST.json"
    manifest = inputs.json(path)
    entries = manifest.get("files", manifest.get("artifacts"))
    require(isinstance(entries, (dict, list)) and bool(entries), f"{project}: unsupported or empty artifact manifest")
    records = ([dict(path=name, **value) for name, value in entries.items()]
               if isinstance(entries, dict) else entries)
    listed = set()
    total_bytes = 0
    for row in records:
        name = row["path"].replace("\\", "/")
        root_relative = name.startswith(("artifacts/", "v14/", "plans/", "config/", "docs/", "scripts/", "baseline/", "evidence/"))
        p = inputs.path(name, ROOT if root_relative else base)
        require(p not in listed, f"{project}: duplicate manifest path {name}")
        require(p != path, f"{project}: self-referential artifact manifest")
        require(inputs.sha(p) == row["sha256"], f"{project}: artifact digest mismatch {name}")
        require(p.stat().st_size == int(row["bytes"]), f"{project}: artifact size mismatch {name}")
        listed.add(p)
        total_bytes += p.stat().st_size
    actual = {p.resolve() for p in base.rglob("*") if p.is_file() and p != path}
    unlisted = sorted(str(p.relative_to(ROOT)) for p in actual - listed)
    require(not unlisted, f"{project}: artifact manifest omits files: {unlisted[:10]}")
    for flag in ("final_complete", "final_executed"):
        if flag in manifest:
            require(manifest[flag] is True, f"{project}: manifest is still pre-final")
    if "documentation_sha256" in manifest:
        inputs.mapping(manifest["documentation_sha256"])
    return dict(status="VERIFIED", manifest=str(path.relative_to(ROOT)), manifest_sha256=inputs.sha(path),
                entries_checked=len(records), listed_bytes=total_bytes, project_files_covered=len(actual), unlisted_files=[])


def iso(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def checkpoints(inputs, directory, marker_name, hash_key, seeds):
    markers = sorted(directory.glob("*/" + marker_name))
    require(len(markers) == 16, f"Expected 16 completed seed checkpoints under {directory}")
    require({p.parent.name for p in markers} == {str(s) for s in seeds}, "Checkpoint directory seed identities differ")
    checked = 0
    for path in markers:
        marker = inputs.json(path)
        require(int(marker["seed"]) == int(path.parent.name), "Checkpoint seed receipt differs from its directory")
        checked += inputs.mapping(marker[hash_key], path.parent)
    return checked


def lock_audit(inputs, project, seeds):
    base = ART / project
    if project == "signal":
        lock_path = ROOT / "v14/signal/LOCK.json"
    elif project == "market":
        lock_path = ROOT / "v14/market/pre_final_lock.json"
    else:
        lock_path = base / "protocol_lock.json"
    lock = inputs.json(lock_path)
    source_key = "source_hashes" if project == "market" else ("files" if project == "physical" else "source_sha256")
    nchecked = inputs.mapping(lock[source_key])
    environment = lock.get("environment", lock.get("runtime"))
    start_environment = None
    prepared_count = 0
    if project in {"device", "twin"}:
        selected = base / "selected_parameters.json"
        require(inputs.sha(selected) == lock["selected_parameters_sha256"], f"{project}: selected-parameter lock mismatch")
        require(inputs.json(selected) == lock["selected_parameters"], f"{project}: embedded selected parameters differ")
        require(lock["seed_registry"]["final"] == seeds, f"{project}: locked final seeds differ")
        start = inputs.json(base / "final/RUN_START.json")
        end = inputs.json(base / "final/COMPLETION.json")
        require(start["source_sha256"] == lock["source_sha256"], f"{project}: final start uses another source")
        require(start["seeds"] == seeds and end["seeds"] == seeds, f"{project}: receipt seed mismatch")
        require(end["complete"] and start["no_repeated_final_samples"] and start["phase"] == "final", f"{project}: incomplete final receipt")
        require(start["baseline_protocol_sha256"] == lock["baseline_protocol_sha256"], f"{project}: final baseline protocol differs from lock")
        frozen = inputs.json(ROOT / "config/frozen_files.json")
        require(lock["baseline_protocol_sha256"] in {r["sha256"] for r in frozen.values()}, f"{project}: baseline protocol is not in frozen inventory")
        require(inputs.sha(base / "final/per_seed.csv") == end["per_seed_sha256"], f"{project}: final loss-table receipt mismatch")
        nchecked += checkpoints(inputs, base / "final/checkpoints", "COMPLETION.json", "sha256", seeds)
        start_environment = start["environment"]
        require(start_environment == environment, f"{project}: recorded final environment differs from lock")
        started, completed = start["started_utc"], end["completed_utc"]
        if project == "twin":
            prepared_count = inputs.mapping(lock["prepared_development_sha256"], base)
            require(end["source_sha256"] == lock["source_sha256"], "Twin source changed during final")
            require(end["environment"] == environment, "Twin completed environment differs from lock")
            require(start["external_csv_sha256"] == lock["external_csv_sha256"], "Twin external CSV receipt differs from lock")
            require(inputs.sha(base / "final/phase_per_seed.csv") == end["phase_per_seed_sha256"], "Twin phase-table receipt mismatch")
            preparation = inputs.json(base / "prepared_final/PREPARATION.json")
            require(preparation["final"] and preparation["year"] == 2018, "Twin preparation is not held-out 2018")
            prepared_count += inputs.mapping(preparation["files"], base / "prepared_final")
    elif project == "signal":
        nchecked += inputs.mapping(lock["artifact_sha256"])
        require(lock["seed_splits"]["final"] == seeds, "Signal locked final seeds differ")
        require(inputs.json(base / "selection.json") == lock["selection"], "Signal selection differs from lock")
        start, end = inputs.json(base / "FINAL_STARTED.json"), inputs.json(base / "FINAL_COMPLETED.json")
        require(start["seeds"] == seeds, "Signal final seed receipt mismatch")
        require(start["lock_sha256"] == end["lock_sha256"] == inputs.sha(lock_path), "Signal lock receipt mismatch")
        require(end["result_sha256"] == inputs.sha(base / "final/per_seed.csv"), "Signal final loss receipt mismatch")
        generated = inputs.json(base / "final/GENERATION.json")
        require(generated["seeds"] == seeds and generated["case_sha256"] == inputs.sha(base / "final/cases.json.gz"), "Signal generated-case receipt mismatch")
        started, completed = start["utc"], end["utc"]
    elif project == "physical":
        for name in lock["files"]:
            if name.endswith("/RUN.json"):
                nchecked += inputs.mapping(inputs.json(ROOT / name)["artifacts"])
        before = inputs.json(base / "baseline_preservation_before.json")
        nchecked += inputs.mapping(before)
        digest = hashlib.sha256(json.dumps(before, sort_keys=True, allow_nan=False).encode()).hexdigest()
        require(digest == lock["frozen_baseline_sha256"], "Physical historical lock mismatch")
        start, end = inputs.json(base / "final_run_started.json"), inputs.json(base / "final/RUN.json")
        require(start["final_evaluation_attempt"] == 1 and start["protocol_lock_sha256"] == inputs.sha(lock_path), "Physical final receipt mismatch")
        require(start["seeds"] == end["seeds"] == seeds, "Physical final seeds differ")
        nchecked += inputs.mapping(end["artifacts"])
        selected = inputs.json(base / "selected_parameters.json")
        digest = hashlib.sha256(json.dumps(selected, sort_keys=True, allow_nan=False).encode()).hexdigest()
        require(end["registry_sha256"] == digest, "Physical final parameter digest differs")
        start_environment = end["runtime"]
        require(start_environment == environment, "Physical recorded final environment differs")
        started, completed = start["started_utc"], end["completed_utc"]
    else:
        selected = inputs.json(ROOT / "v14/market/selected_parameters.json")
        require(selected["selected_candidate"] == lock["selected_candidate"], "Market selected candidate differs")
        require(lock["final_seeds"] == seeds, "Market final seed lock differs")
        start, end = inputs.json(base / "final/final_run_started.json"), inputs.json(base / "final/completion.json")
        require(start["protocol_lock_sha256"] == end["protocol_lock_sha256"] == inputs.sha(lock_path), "Market final lock receipt mismatch")
        require(start["single_registered_evaluation"] and end["seeds"] == seeds and end["cases"] == 32, "Market final completion mismatch")
        require(end["source_hashes"] == lock["source_hashes"], "Market source changed during final")
        execution = inputs.json(base / "final/execution_lock.json")
        require(execution["source_hashes"] == lock["source_hashes"], "Market execution source differs")
        start_environment = execution["environment"]
        require(start_environment == environment, "Market recorded execution environment differs")
        markers = sorted((base / "final").glob("*_seed*/case_complete.json"))
        require(len(markers) == 32, "Market needs 16 seeds times 2 sites")
        sites = inputs.json(ROOT / "v14/market/protocol.json")["external"]["sites_reserved"]
        expected_cases = set(itertools.product(seeds, sites))
        observed_cases = set()
        for path in markers:
            marker = inputs.json(path)
            identity = (int(marker["seed"]), marker["domain"])
            require(identity not in observed_cases and marker["phase"] == "final", "Market duplicated or nonfinal case receipt")
            observed_cases.add(identity)
            require(path.parent.name == f"{identity[1]}_seed{identity[0]}", "Market case directory differs from seed/site receipt")
            require(marker["source_hashes"] == lock["source_hashes"], "Market case source differs")
            nchecked += inputs.mapping(marker["artifact_sha256"], path.parent)
        require(observed_cases == expected_cases, "Market case receipt seed/site grid differs")
        started, completed = start["started_utc"], end["completed_utc"]
    locked_time = lock.get("locked_utc", lock.get("created_utc"))
    require(iso(locked_time) <= iso(started) <= iso(completed), f"{project}: final chronology contradicts lock")
    return dict(status="VERIFIED", lock_path=str(lock_path.relative_to(ROOT)), lock_sha256=inputs.sha(lock_path),
        locked_utc=locked_time, final_started_utc=started, final_completed_utc=completed,
        hash_entries_checked=nchecked, prepared_hash_entries_checked=prepared_count,
        recorded_lock_environment=environment, recorded_final_environment=start_environment,
        environment_scope=("Final execution environment receipt matches the lock" if start_environment is not None
                           else "Environment is recorded by the source lock; no separate final runtime environment receipt exists"),
        no_rerun_claim_scope="Consistent saved exclusive-start/completion receipts; execution history is not re-created by this audit")


def baseline_and_seeds(inputs):
    frozen = inputs.json(ROOT / "config/frozen_files.json")
    require(len(frozen) == 762, f"Frozen baseline inventory is {len(frozen)}, expected 762")
    inputs.mapping({name: value["sha256"] for name, value in frozen.items()})
    registered = inputs.json(ROOT / "config/v14_seed_registry.json")
    require(set(registered) == {x[1] for x in PROJECTS.values()}, "Registered project set changed")
    owners = {}
    groups = []
    for project, (_, key, _) in PROJECTS.items():
        for phase, count in (("development", 8), ("selection", 8), ("final", 16)):
            values = registered[key][phase]
            require(len(values) == count and len(set(values)) == count, f"{project}/{phase}: incorrect registered count")
            for seed in values:
                require(isinstance(seed, int), "A registered seed is not an integer")
                require(seed not in owners, f"Registered seed {seed} overlaps {owners.get(seed)} and {project}/{phase}")
                owners[seed] = project + "/" + phase
            groups.append(dict(project=project, phase=phase, count=count, seeds=values))
    return registered, dict(status="VERIFIED", files_verified=762,
        manifest_sha256=inputs.sha(ROOT / "config/frozen_files.json")), dict(status="VERIFIED", globally_disjoint=True,
        registered_seeds=160, registry_sha256=inputs.sha(ROOT / "config/v14_seed_registry.json"), groups=groups,
        scope="All registered development/selection/final seeds; historical/debug seed identities are not new statistical samples")


def self_check():
    np.testing.assert_allclose(holm([.03, .01, .04]), [.06, .03, .06], atol=1e-15)
    seeds = list(range(16))
    means = pd.DataFrame({"a": np.arange(16, dtype=float), "b": np.arange(16, dtype=float) + 1}, index=seeds)
    row = paired("test", "test", "test", "test", "test", means, "a", "b", seeds)
    require(row["n"] == 16 and row["difference"] == -1 and row["ci95_low"] == row["ci95_high"] == -1,
            "Internal paired-statistic check failed")
    same_number(row["sign_p"], 2 / 2**16, "Internal exact-sign check", probability=True)
    # Negative checks use only in-memory synthetic data, never registered seeds.
    rejected = []
    checks = [
        ("missing paired seed rejected", lambda: paired("test", "test", "test", "test", "test", means.iloc[:-1], "a", "b", seeds)),
        ("changed saved statistic rejected", lambda: same_number(1., 2., "negative self check")),
        ("missing declared cell rejected", lambda: cube(pd.DataFrame({"seed": seeds, "cell": ["a"] * 16, "loss": [1.] * 16}),
                                                         seeds, ["cell"], [["a", "b"]], "loss", "negative self check")),
    ]
    for name, action in checks:
        try:
            action()
        except AuditError:
            rejected.append(name)
        else:
            raise AuditError(f"Internal negative check failed: {name}")
    return dict(passed=True, cases=["Holm ordering/monotonicity", "constant paired difference", "exact 16-pair sign probability"] + rejected)


def verification_environment():
    names = ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl")
    return dict(python=platform.python_version(), platform=platform.platform(),
        packages={name: importlib.metadata.version(name) for name in names},
        thread_environment={name: os.environ[name] for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        scope="Current independent arithmetic/hash audit environment only; this does not claim scientific execution on another operating system")


def write_outputs(report, comparisons):
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["project", "scope", "metric", "family", "family_size", "comparison", "candidate", "reference", "n",
        "candidate_mean", "reference_mean", "difference", "relative_change_fraction", "ci95_low", "ci95_high",
        "paired_standard_error", "t_statistic", "degrees_of_freedom",
        "t_p", "holm_p", "sign_p", "sign_holm_diagnostic", "wins", "ties", "losses",
        "practical_improvement_fraction", "practical_simultaneous_upper", "saved_report_validated"]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(comparisons)
    report["comparisons_csv_sha256"] = hashlib.sha256(CSV_OUT.read_bytes()).hexdigest()
    with JSON_OUT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true", help="Staging only: permit missing projects in exit status; report stays INCOMPLETE and passed=false")
    args = parser.parse_args()
    inputs = Inputs()
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), version=14,
        verifier_source_sha256=inputs.sha(Path(__file__)),
        independent_project_runtime_imports=False, scientific_experiments_rerun=False,
        expected_projects=5, expected_primary_contrasts=18, expected_holm_families=7,
        verification_environment=verification_environment(), self_checks=self_check(),
        input_scope="Saved seed/cell loss tables, statistical reports, source/parameter locks and manifests",
        statistical_scope="No pooled cross-project score; each project's native estimand and within-project comparison family remain separate",
        external_scope="Market and Twin share two sites; 16 seeds per project do not create 16 households or independent cross-project population replications",
        sign_holm_scope="Same prespecified comparison families; diagnostic where not reported or used for promotion by the project",
        validity_scope="This audit checks arithmetic, registered samples and saved-byte consistency. It does not replace project-specific timing, masking, physical or cost audits.",
        only_write_targets=[str(JSON_OUT.relative_to(ROOT)), str(CSV_OUT.relative_to(ROOT))], projects={}, errors=[])
    comparisons = []
    try:
        registry, report["frozen_baseline"], report["registered_seeds"] = baseline_and_seeds(inputs)
    except Exception as e:
        registry = None
        report["errors"].append(dict(section="baseline_and_seeds", error=str(e), type=type(e).__name__))
    for project, (title, key, expected_count) in PROJECTS.items():
        project_report = dict(name=title, expected_primary_contrasts=expected_count)
        report["projects"][project] = project_report
        missing = [name for name in REQUIRED[project] if not (ROOT / name).is_file()]
        if missing:
            project_report.update(status="INCOMPLETE", missing_files=missing)
            continue
        if registry is None:
            project_report.update(status="BLOCKED", reason="Global baseline/seed audit failed")
            continue
        try:
            project_report["lock"] = lock_audit(inputs, project, registry[key]["final"])
            project_report["artifact_manifest"] = artifact_manifest(inputs, project)
            project_report["statistics"] = statistical_audit(inputs, project, registry[key]["final"])
            require(project_report["statistics"]["primary_contrasts"] == expected_count, "Primary contrast count differs")
            comparisons.extend(project_report["statistics"]["comparisons"])
            project_report["status"] = "VERIFIED"
        except Exception as e:
            project_report.update(status="FAILED", error=str(e), error_type=type(e).__name__,
                                  traceback=traceback.format_exc(limit=4))
            report["errors"].append(dict(project=project, error=str(e), type=type(e).__name__))
    try:
        inputs.unchanged()
        report["existing_inputs_unchanged_during_read"] = True
    except AuditError as e:
        report["existing_inputs_unchanged_during_read"] = False
        report["errors"].append(dict(section="read_only_input_snapshot", error=str(e)))
    complete = all(p["status"] == "VERIFIED" for p in report["projects"].values())
    families = {r["family"] for r in comparisons}
    report.update(completed_projects=sum(p["status"] == "VERIFIED" for p in report["projects"].values()),
        primary_contrasts_recomputed=len(comparisons), holm_families_recomputed=len(families),
        all_recomputed_independent_sample_sizes_16=all(r["n"] == 16 for r in comparisons),
        unique_input_files_hashed=len(inputs.digests), passed=bool(complete and not report["errors"] and len(comparisons) == 18 and len(families) == 7))
    report["status"] = "PASS" if report["passed"] else ("FAILED" if report["errors"] else "INCOMPLETE")
    write_outputs(report, comparisons)
    print(json.dumps({k: report[k] for k in ("status", "passed", "completed_projects", "primary_contrasts_recomputed", "holm_families_recomputed", "unique_input_files_hashed")}, indent=2))
    for problem in report["errors"]:
        print(json.dumps(problem), file=sys.stderr)
    if report["passed"]:
        return 0
    if report["errors"]:
        return 1
    return 0 if args.allow_incomplete else 2


if __name__ == "__main__":
    raise SystemExit(main())
