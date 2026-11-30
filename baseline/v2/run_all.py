"""Reproduce v2 in isolated subprocesses and compare the five result tables.

The v1 package is retained. This runner neither previews files nor starts an
external service. Use a fresh output directory for every experiment.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECTS = ("market_signal", "physical", "twinresolve", "deviceguard")
TABLES = {
    "market_signal": ("market_rows.csv", "signal_rows.csv"),
    "physical": ("per_seed.csv",),
    "twinresolve": ("per_seed.csv",),
    "deviceguard": ("all_runs.csv",),
}


def original_integrity():
    expected = json.loads((HERE / "original_snapshot.json").read_text())["files"]
    failures = [name for name, sha in expected.items()
                if not (ROOT / name).is_file() or
                hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha]
    if failures:
        raise RuntimeError(f"v1 files differ from retained snapshot: {failures}")
    return {"checked_files": len(expected), "changed_files": failures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=1, choices=[1, 2, 3, 4])
    ap.add_argument("--only", nargs="+", choices=PROJECTS, default=list(PROJECTS))
    ap.add_argument("--tests-only", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Output must be empty; completed artifacts are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    env = dict(os.environ)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    snapshot = original_integrity()
    began = datetime.now(timezone.utc).isoformat()

    def execute(project, stage, command):
        start = time.perf_counter()
        completed = subprocess.run(command, cwd=HERE / project, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (logs / f"{project}_{stage}.txt").write_text(completed.stdout)
        result = {"project": project, "stage": stage, "command": command,
                  "returncode": completed.returncode, "seconds": time.perf_counter() - start}
        print(f"{project} {stage}: {'passed' if completed.returncode == 0 else 'FAILED'}", flush=True)
        if completed.returncode:
            raise RuntimeError(f"{project} {stage} failed; inspect its retained log")
        return result

    def work(project):
        runs = []
        if not args.skip_tests:
            runs.append(execute(project, "tests", [sys.executable, "-B", "-m", "unittest", "discover", "-v"]))
        comparisons = []
        if not args.tests_only:
            runs.append(execute(project, "experiment", [sys.executable, "-B", str(HERE / project / "run.py"),
                                                        "--output", str(out / project)]))
            import pandas as pd
            for name in TABLES[project]:
                source, repeated = HERE / project / "results" / name, out / project / name
                a, b = pd.read_csv(source), pd.read_csv(repeated)
                pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-10, atol=1e-12)
                comparisons.append({"project": project, "file": name, "rows": len(a),
                                    "match": True, "rtol": 1e-10, "atol": 1e-12,
                                    "snapshot_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        return {"runs": runs, "comparisons": comparisons}

    if args.workers == 1:
        records = [work(p) for p in args.only]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            records = list(pool.map(work, args.only))
    final = {"status": "passed", "started_utc": began,
             "finished_utc": datetime.now(timezone.utc).isoformat(),
             "records": records, "original_integrity": original_integrity(),
             "initial_integrity": snapshot, "tests_only": args.tests_only}
    (out / "verification.json").write_text(json.dumps(final, indent=2) + "\n")
    print("Requested v2 checks completed.")


if __name__ == "__main__":
    main()
