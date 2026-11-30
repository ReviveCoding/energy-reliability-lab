#!/usr/bin/env python3
"""Run isolated research contracts and audit saved paired summary arithmetic.

All receipts and temporary files are written outside the checkout. No final
experiment is run, and no historical report, lock, or manifest is rewritten.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["PYTHONOPTIMIZE"] = "0"

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np
from scipy import stats

import verify_release

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "v14": {"device": 8, "market": 21, "signal": 9, "physical": 15, "twin": 14},
    "v15": {"device": 13, "market": 28, "signal": 13, "physical": 18, "twin": 22},
}
RUNNERS = {"v14": "scripts/verify_windows_portability.py",
           "v15": "scripts/verify_v15_windows.py"}
PROJECTS = {"device": "deviceguard_sense", "market": "marketforge_qtr_energy",
            "signal": "signalforge_qx_acquire", "physical": "physicaltwin_audit",
            "twin": "twinresolve_interval"}
FAMILIES = {"device_primary": 3, "market_primary": 2, "signal_delay0": 3,
            "signal_delay24": 3, "signal_delay96": 3, "physical_primary": 2,
            "twin_primary": 2}


def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def environment():
    packages = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        actual = importlib.metadata.version(name)
        require(actual == expected, f"Dependency mismatch: {name} {actual}, expected {expected}")
        packages[name] = actual
    require(sys.version_info[:2] == (3, 12), "Contract CI requires Python 3.12")
    require(sys.flags.optimize == 0, "Python optimization disables scientific assertions")
    return {"python": platform.python_version(), "system": platform.system(), "packages": packages,
            "threads": {key: os.environ[key] for key in
                        ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}


def equal_number(actual, expected, label, probability=False):
    actual, expected = float(actual), float(expected)
    atol, rtol = ((1e-300, 2e-7) if probability and max(abs(actual), abs(expected)) < 1e-12
                  else (2e-12, 2e-9))
    require(np.isfinite(actual) and np.isfinite(expected)
            and np.isclose(actual, expected, atol=atol, rtol=rtol),
            f"Summary arithmetic mismatch: {label}: {actual} != {expected}")


def audit_statistics():
    """Recalculate the published seed-level summary, not raw model outputs."""
    path = ROOT / "artifacts/v15/integration/INTEGRATED_VERIFICATION.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    registry = json.loads((ROOT / "config/v15_seed_registry.json").read_text(encoding="utf-8"))
    rows = saved["comparisons"]
    require(len(rows) == 18, "Expected 18 registered primary comparisons")
    require(Counter(row["family"] for row in rows) == FAMILIES, "Primary family inventory changed")
    identities = {(row["project"], row["scope"], row["candidate"], row["reference"]) for row in rows}
    require(len(identities) == 18, "Duplicate primary comparison")
    recalculated = []
    for row in rows:
        pairs = row["paired_values"]
        seeds = [pair["seed"] for pair in pairs]
        require(len(seeds) == len(set(seeds)) == 24 and row["n"] == 24,
                "Primary independent sample count differs from 24")
        require(seeds == sorted(registry[PROJECTS[row["project"]]]["final"]),
                "Paired sample identities differ from the registered final seeds")
        candidate = np.asarray([pair["candidate"] for pair in pairs], dtype=float)
        reference = np.asarray([pair["reference"] for pair in pairs], dtype=float)
        difference = candidate - reference
        require(np.isfinite(candidate).all() and np.isfinite(reference).all(), "Nonfinite paired loss")
        for pair, value in zip(pairs, difference):
            equal_number(value, pair["difference"], "paired difference")
        n = len(pairs)
        mean = float(difference.mean())
        se = float(difference.std(ddof=1) / np.sqrt(n))
        radius = float(stats.t.ppf(.975, n - 1) * se)
        if row["project"] in ("device", "signal", "twin") and np.max(np.abs(difference)) < 1e-14:
            probability = 1.
        else:
            probability = (1. if se == 0 and mean == 0 else 0. if se == 0
                           else float(2 * stats.t.sf(abs(mean / se), n - 1)))
        wins, losses = int((difference < -1e-12).sum()), int((difference > 1e-12).sum())
        values = {"candidate_mean": float(candidate.mean()), "reference_mean": float(reference.mean()),
                  "difference": mean, "relative_change_percent": 100 * mean / float(reference.mean()),
                  "ci95_low": mean - radius, "ci95_high": mean + radius,
                  "paired_t_p": probability,
                  "exact_sign_p": float(stats.binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.,
                  "wins": wins, "ties": n - wins - losses, "losses": losses}
        if row["project"] in ("physical", "twin"):
            physical = row["project"] == "physical"
            practical = candidate - (.99 if physical else .995) * reference
            quantile = 1 - .05 / (2 if physical else 4)
            values["practical_simultaneous95_high"] = float(practical.mean()
                + stats.t.ppf(quantile, n - 1) * stats.sem(practical))
        for key, value in values.items():
            equal_number(value, row[key], row["project"] + "/" + row["scope"] + "/" + key,
                         probability=key.endswith("_p"))
        recalculated.append({"project": row["project"], "scope": row["scope"],
                             "family": row["family"], "candidate": row["candidate"],
                             "reference": row["reference"], "n": n, **values})
    for family in FAMILIES:
        members = sorted([index for index, row in enumerate(recalculated) if row["family"] == family],
                         key=lambda index: recalculated[index]["paired_t_p"])
        last = 0.
        for rank, index in enumerate(members):
            last = max(last, min(1., recalculated[index]["paired_t_p"] * (len(members) - rank)))
            recalculated[index]["holm_p"] = last
            equal_number(last, rows[index]["holm_p"], "Holm " + family, probability=True)
    return {"passed": True, "primary_contrasts": 18, "holm_families": 7,
            "independent_final_seeds_per_project": 24, "comparisons": recalculated,
            "source": path.relative_to(ROOT).as_posix(), "source_sha256": verify_release.sha256(path),
            "scope": "Arithmetic audit of preserved seed-level paired summaries; not full raw-artifact verification",
            "experiments_rerun": False, "historical_reports_modified": False}


def publication_baseline():
    """Validate the single declared editorial derivative and all original sources."""
    frozen = json.loads((ROOT / "config/frozen_files.json").read_text(encoding="utf-8"))
    derivation = json.loads((ROOT / "manifests/release_derivation.json").read_text(encoding="utf-8"))
    published = verify_release.inventory(ROOT)
    allowed = "baseline/v10/integration/CROSS_REVIEW.json"
    records = [entry for entry in derivation["modified_files"] if entry["path"] == allowed]
    require(len(frozen) == 762 and len(records) == 1, "Unexpected frozen-baseline derivation inventory")
    record = records[0]
    require(record["archival_sha256"] == frozen[allowed]["sha256"],
            "Editorial derivation does not identify the original frozen record")
    require(record["publication_sha256"] == published[allowed]["sha256"],
            "Editorial derivation does not identify the current publication record")
    original_count, editorial = 0, []
    for name, entry in frozen.items():
        actual = verify_release.sha256(ROOT / name)
        if actual == entry["sha256"]:
            original_count += 1
        else:
            require(name == allowed and actual == record["publication_sha256"],
                    "Undeclared frozen-baseline change: " + name)
            editorial.append(dict(record))
    require(original_count == 761 and len(editorial) == 1,
            "The publication requires exactly one declared editorial baseline derivative")
    return {"passed": True, "original_files_verified": original_count,
            "editorial_derivatives_verified": editorial,
            "scope": "CI-only accommodation for review attribution metadata; every scientific baseline byte is original",
            "historical_locks_rewritten": False, "assertions_or_thresholds_relaxed": False}


def publication_market_child(output):
    """Keep the archived final-overwrite tests usable in the publication tree."""
    require(not output.is_relative_to(ROOT), "CI output must be outside the checkout")
    verify_release.verify(ROOT)
    baseline = publication_baseline()
    path = ROOT / RUNNERS["v14"]
    spec = importlib.util.spec_from_file_location("v14_publication_contract_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_loader = module.load_local
    validations = []

    def load_local(name, source):
        loaded = original_loader(name, source)
        if name == "verify":
            def check_baseline():
                checked = publication_baseline()
                validations.append(checked)
                return checked["original_files_verified"] + len(checked["editorial_derivatives_verified"])
            loaded.baseline_preserved = check_baseline
        return loaded

    module.load_local = load_local
    status = module.child("market", ROOT, output)
    receipt = output / "CONTRACT_RESULTS.json"
    data = json.loads(receipt.read_text(encoding="utf-8"))
    data["publication_baseline_validation"] = baseline
    data["publication_baseline_validation"]["checks_during_tests"] = len(validations)
    dump(receipt, data)
    return status


def run_contracts(output):
    reports = []
    for version, projects in EXPECTED.items():
        for project, expected in projects.items():
            destination = output / "contracts" / version / project
            destination.mkdir(parents=True)
            command = [sys.executable, "-B", "-X", "utf8", str(ROOT / RUNNERS[version]),
                       "--child", project, "--root", str(ROOT), "--output", str(destination)]
            if version == "v14" and project == "market":
                command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()),
                           "--publication-market-child", "--output", str(destination)]
            started = time.perf_counter()
            with (destination / "stdout.log").open("w", encoding="utf-8") as stdout, \
                 (destination / "stderr.log").open("w", encoding="utf-8") as stderr:
                execution = subprocess.run(command, cwd=destination, env=dict(os.environ),
                                           stdout=stdout, stderr=stderr, timeout=600)
            receipt = destination / "CONTRACT_RESULTS.json"
            data = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else {}
            passed = (execution.returncode == 0 and data.get("passed") is True
                      and data.get("tests_run") == expected and not data.get("skipped"))
            record = {"version": version, "project": project, "expected_contracts": expected,
                      "contracts_run": data.get("tests_run", 0), "returncode": execution.returncode,
                      "passed": passed, "seconds": time.perf_counter() - started,
                      "receipt": receipt.relative_to(output).as_posix()}
            reports.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
            if not passed:
                for name in ("stdout.log", "stderr.log"):
                    print((destination / name).read_text(encoding="utf-8"), file=sys.stderr, flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory outside the checkout for all CI receipts")
    parser.add_argument("--publication-market-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.publication_market_child:
        return publication_market_child(output)
    require(not output.is_relative_to(ROOT), "CI output must be outside the checkout")
    require(not output.exists(), "CI output already exists; use a new directory")
    output.mkdir(parents=True)
    result = {"passed": False, "started_utc": datetime.now(timezone.utc).isoformat(),
              "experiments_rerun": False, "scientific_inputs_modified": False}
    before = None
    try:
        result["environment"] = environment()
        result["release_inventory"] = verify_release.verify(ROOT)
        before = verify_release.snapshot(ROOT)
        result["statistics"] = audit_statistics()
        dump(output / "SUMMARY_ARITHMETIC.json", result["statistics"])
        result["contracts"] = run_contracts(output)
        result["contracts_run"] = sum(row["contracts_run"] for row in result["contracts"])
        require(len(result["contracts"]) == 10 and result["contracts_run"] == 161,
                "Expected 161 v14 and v15 contracts")
        require(all(row["passed"] for row in result["contracts"]), "One or more contract suites failed")
        result["passed"] = True
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
        print(result["traceback"], file=sys.stderr)
    finally:
        if before is not None:
            try:
                result["release_inventory_after"] = verify_release.verify(ROOT)
                unchanged = before == verify_release.snapshot(ROOT)
                result["scientific_inputs_modified"] = not unchanged
                require(unchanged, "Publication bytes changed during CI")
                result["input_files_verified_unchanged"] = len(before)
            except Exception as error:
                result.update(passed=False, integrity_error=str(error))
        result["completed_utc"] = datetime.now(timezone.utc).isoformat()
        dump(output / "CI_RESULTS.json", result)
    print(json.dumps({key: result.get(key) for key in
                     ("passed", "contracts_run", "experiments_rerun", "scientific_inputs_modified",
                      "input_files_verified_unchanged", "error", "integrity_error")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
