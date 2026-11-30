#!/usr/bin/env python3
"""Run the 94 v15 contracts without rerunning final experiments.

Usage on Windows:
  python -B scripts/verify_v15_windows.py \
    --worktree-parent E:\\Project11\\energy-v15-worktrees \
    --output E:\\Project11\\energy-v15-delivery\\20261130\\portability

Each project runs in a fresh process. Evidence and temporary files are confined
to --output, which must be outside all repositories. The native select module
is loaded before any historical import. Signal and Physical tests are imported and run through unittest, never through
their evidence-writing __main__ blocks; native select and exact local adapters
are preloaded before historical imports. Two test-only adapters canonicalize
Windows path separators and close a test NPZ handle before temporary cleanup.
All scientific code, thresholds and assertions remain unchanged. The initial
92/94 unadapted result is retained separately. This is a contract-portability audit,
not a Windows replay of the locked final scientific evaluation.
"""
from __future__ import annotations

import select  # Native extension first, before any baseline can change sys.path.
import os
import sys
sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time
import traceback
import unittest


EXPECTED = {"device": 13, "market": 28, "signal": 13, "physical": 18, "twin": 22}
SCRIPT = Path(__file__).resolve()
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(root, *args, binary=False):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    # The authorized E: worktrees use a filesystem without recorded ownership.
    # Trust only this explicit worktree for this read-only command, not globally.
    result = subprocess.run(["git", "-c", "safe.directory=" + str(root), "-C", str(root), *args], check=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    return result.stdout if binary else result.stdout.decode("utf-8", errors="strict").strip()


def environment():
    versions = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "joblib", "threadpoolctl", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version, executable=sys.executable, system=platform.system(),
                platform=platform.platform(), machine=platform.machine(), packages=versions,
                thread_environment={k: os.environ.get(k) for k in THREADS},
                native_select_path=getattr(select, "__file__", "built-in"),
                scope="Environment for contract tests only; separate from the locked final scientific execution")


def tracked_snapshot(root):
    paths = git(root, "ls-files", "-z", binary=True).decode("utf-8").split("\0")
    files = {}
    for name in paths:
        if not name:
            continue
        path = root / name
        require(path.is_file(), f"Missing tracked file: {path}")
        files[name] = dict(bytes=path.stat().st_size, sha256=sha(path))
    return dict(head=git(root, "rev-parse", "HEAD"), branch=git(root, "branch", "--show-current"),
                status_porcelain=git(root, "status", "--porcelain=v1", "--untracked-files=all"),
                tracked_file_count=len(files), files=files)


def baseline_check(root):
    manifest = root / "config/frozen_files.json"
    registered = json.loads(manifest.read_text(encoding="utf-8"))
    require(len(registered) == 762, f"Frozen baseline inventory has {len(registered)} files; expected 762")
    failures = []
    for name, entry in registered.items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), "Frozen baseline path escapes worktree")
        if not path.is_file() or sha(path) != entry["sha256"]:
            failures.append(name)
    require(not failures, f"Frozen baseline digest mismatch or missing files: {failures[:10]}")
    return dict(passed=True, files_verified=762, manifest_sha256=sha(manifest))


def discover_worktrees(parent):
    require(parent.is_dir(), f"Worktree parent does not exist: {parent}")
    directories = [p.resolve() for p in parent.iterdir() if p.is_dir() and (p / ".git").exists()]
    roots = {}
    for project in EXPECTED:
        candidates = []
        for path in directories:
            if (path / "v15" / project).is_dir() and git(path, "branch", "--show-current") == "v15/" + project:
                candidates.append(path)
        require(len(candidates) == 1, f"Expected one v15/{project} worktree under {parent}; found {candidates}")
        roots[project] = candidates[0]
    require(len(set(roots.values())) == 5, "Expected five distinct project worktrees")
    return roots


def require_external_output(output, roots):
    for root in roots:
        require(not output.is_relative_to(root), f"Output must be outside worktree: {root}")
    # Also reject the integration repository containing this runner.
    if (SCRIPT.parents[1] / ".git").exists():
        require(not output.is_relative_to(SCRIPT.parents[1]), "Output must be outside the integration repository")


def confine_python_writes(output):
    """Fail a Python-level attempted write outside the chosen evidence folder."""
    def check(path):
        if isinstance(path, int) or path is None:
            return  # stdout/stderr descriptors were opened by the parent.
        resolved = Path(os.fsdecode(path)).resolve()
        if not resolved.is_relative_to(output):
            raise PermissionError(f"Portability audit refused a write outside --output: {resolved}")

    def audit(event, args):
        if event == "open":
            path, mode, flags = args
            writes = isinstance(mode, str) and any(c in mode for c in "wax+")
            writes |= bool(isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writes:
                check(path)
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.utime", "os.truncate"}:
            check(args[0])
        elif event in {"os.rename", "os.link", "os.symlink"}:
            check(args[0]); check(args[1])
    sys.addaudithook(audit)


def load_local(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, f"Cannot load local module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_ids(suite):
    result = []
    for entry in suite:
        result.extend(test_ids(entry) if isinstance(entry, unittest.TestSuite) else [entry.id()])
    return result


def portable_case(project, original, evidence):
    """Adapt only an identified OS-dependent test mechanic; retain assertions."""
    path = SCRIPT.parents[1] / "portability" / "v15" / (project + "_test_adapter.py")
    adapter = load_local(project + "_test_adapter", path)
    case = adapter.adapt(original)
    evidence.setdefault("test_portability_adapters", []).append({
        "project": project, "adapter": str(path), "adapter_sha256": sha(path),
        "original_test_source": str(original.__file__), "original_test_sha256": sha(Path(original.__file__)),
        "overridden_method": ("test_lock_scope_includes_plan_and_data_contract" if project == "market" else
                              "test_teacher_saved_postaudit_loss_and_distinct_streams"),
        "scope": "Path separator normalization" if project == "market" else "Close test-only NPZ before temporary directory cleanup",
        "scientific_source_modified": False, "assertions_or_thresholds_relaxed": False,
    })
    return unittest.defaultTestLoader.loadTestsFromTestCase(case)


def child(project, root, output):
    root, output = root.resolve(), output.resolve()
    require_external_output(output, [root])
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "temporary"
    temporary.mkdir(exist_ok=True)
    tempfile.tempdir = str(temporary)
    for key in ("TEMP", "TMP", "TMPDIR", "JOBLIB_TEMP_FOLDER"):
        os.environ[key] = str(temporary)
    os.environ["MPLCONFIGDIR"] = str(temporary / "matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(temporary / "cache")
    confine_python_writes(output)
    evidence = dict(project=project, expected_contracts=EXPECTED[project], environment=environment(),
                    final_evaluation_rerun=False, started_utc=datetime.now(timezone.utc).isoformat(), passed=False)
    started = time.perf_counter()
    try:
        project_dir = root / "v15" / project
        sys.path.insert(0, str(project_dir))
        # Every project has its own subprocess because frozen ancestors use
        # generic module names. Import exact local adapters before local run.
        load_local("methods", project_dir / "methods.py")
        sys.path.insert(0, str(project_dir))
        if project == "market":
            load_local("external_adapter", project_dir / "external_adapter.py")
            load_local("run", project_dir / "run.py")
            load_local("verify", project_dir / "verify.py")
        elif project == "twin":
            load_local("external", project_dir / "external.py")
            load_local("verify", project_dir / "verify.py")
        elif project == "physical":
            run = load_local("run", project_dir / "run.py")
        sys.path.insert(0, str(project_dir))
        if project in {"device", "signal", "physical"}:
            name = "tests.py" if project == "physical" else "test_contracts.py"
            module = load_local(project + "_portability_contracts", project_dir / name)
            if project == "physical":
                require(module.run is run and Path(run.__file__).resolve() == project_dir / "run.py", "Physical local run binding failed")
            suite = (portable_case(project, module, evidence) if project == "physical" else
                     unittest.defaultTestLoader.loadTestsFromModule(module))
        elif project == "market":
            suite = unittest.TestSuite()
            for name in ("test_external", "test_methods", "test_lock_statistics"):
                module = load_local(name, project_dir / (name + ".py"))
                suite.addTests(portable_case(project, module, evidence) if name == "test_lock_statistics" else
                               unittest.defaultTestLoader.loadTestsFromModule(module))
        else:
            suite = unittest.defaultTestLoader.discover(str(project_dir), pattern="test_*.py", top_level_dir=str(project_dir))
        identifiers = test_ids(suite)
        require(len(identifiers) == EXPECTED[project] and len(set(identifiers)) == EXPECTED[project],
                f"{project}: discovered {len(identifiers)} tests, expected {EXPECTED[project]}")
        result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
        evidence.update(tests_run=result.testsRun, test_ids=identifiers,
            failures=[dict(test=t.id(), traceback=why) for t, why in result.failures],
            errors=[dict(test=t.id(), traceback=why) for t, why in result.errors],
            skipped=[dict(test=t.id(), reason=why) for t, why in result.skipped],
            passed=bool(result.wasSuccessful() and not result.skipped and result.testsRun == EXPECTED[project]))
        require(evidence["tests_run"] == EXPECTED[project], "Executed contract count differs")
    except Exception as error:
        evidence.update(passed=False, exception=str(error), traceback=traceback.format_exc())
    evidence.update(completed_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - started)
    dump(output / "CONTRACT_RESULTS.json", evidence)
    return 0 if evidence["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree-parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-non-windows", action="store_true", help="Exercise the harness locally, explicitly without a Windows portability claim")
    parser.add_argument("--child", choices=list(EXPECTED), help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        require(args.root is not None, "A child process requires its worktree root")
        return child(args.child, args.root, args.output)
    require(args.worktree_parent is not None, "--worktree-parent is required")
    require(platform.system() == "Windows" or args.allow_non_windows, "Run on Windows, or use --allow-non-windows only for a labeled harness diagnostic")
    roots = discover_worktrees(args.worktree_parent.resolve())
    output = args.output.resolve()
    require_external_output(output, roots.values())
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "WINDOWS_PORTABILITY_VERIFICATION.json"
    require(not report_path.exists(), f"Evidence already exists; choose a new --output directory: {report_path}")
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(), expected_contracts=94,
                  verifier_sha256=sha(SCRIPT), environment=environment(), projects={}, final_evaluation_rerun=False,
                  scope="94 development/synthetic contracts with two documented OS test adapters; original scientific files unchanged; no final-seed evaluation or parameter changes",
                  output=str(output), windows_test_environment=platform.system() == "Windows")
    for project, root in roots.items():
        project_output = output / project
        project_output.mkdir(exist_ok=True)
        current = dict(worktree=str(root), expected_contracts=EXPECTED[project], passed=False)
        report["projects"][project] = current
        before = None
        try:
            before = tracked_snapshot(root)
            dump(project_output / "TRACKED_FILES_BEFORE.json", before)
            require(before["branch"] == "v15/" + project, f"{project}: wrong branch")
            require(before["status_porcelain"] == "", f"{project}: worktree is dirty before testing")
            current["baseline_before"] = baseline_check(root)
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", PYTHONOPTIMIZE="0", GIT_OPTIONAL_LOCKS="0")
            env.update({key: "1" for key in THREADS})
            command = [sys.executable, "-B", "-X", "utf8", str(SCRIPT), "--child", project,
                       "--root", str(root), "--output", str(project_output)]
            current["command"] = command
            with (project_output / "stdout.log").open("w", encoding="utf-8") as stdout, (project_output / "stderr.log").open("w", encoding="utf-8") as stderr:
                result = subprocess.run(command, cwd=project_output, env=env, stdout=stdout, stderr=stderr, timeout=600)
            current["returncode"] = result.returncode
            child_report = project_output / "CONTRACT_RESULTS.json"
            require(child_report.is_file(), f"{project}: isolated child did not produce its result receipt")
            tests = json.loads(child_report.read_text(encoding="utf-8"))
            current["contract_results"] = tests
            current["baseline_after"] = baseline_check(root)
            current["passed"] = result.returncode == 0 and tests["passed"]
        except Exception as error:
            current.update(passed=False, exception=str(error), traceback=traceback.format_exc())
        finally:
            try:
                after = tracked_snapshot(root)
                dump(project_output / "TRACKED_FILES_AFTER.json", after)
                identical = before is not None and after == before and after["status_porcelain"] == ""
                current["tracked_bytes_and_git_state_unchanged"] = identical
                current["passed"] = current["passed"] and identical
            except Exception as error:
                current.update(passed=False, snapshot_error=str(error))
        dump(project_output / "PROJECT_VERIFICATION.json", current)
        print(json.dumps(dict(project=project, passed=current["passed"],
                              tests_run=current.get("contract_results", {}).get("tests_run", 0))), flush=True)
    report["contracts_run"] = sum(p.get("contract_results", {}).get("tests_run", 0) for p in report["projects"].values())
    report["all_contracts_passed"] = all(p["passed"] for p in report["projects"].values()) and report["contracts_run"] == 94
    report["windows_portability_verified"] = report["windows_test_environment"] and report["all_contracts_passed"]
    report["status"] = ("PASS_WINDOWS_CONTRACTS" if report["windows_portability_verified"] else
                        "PASS_NON_WINDOWS_HARNESS_DIAGNOSTIC" if report["all_contracts_passed"] else "FAILED")
    report["completed_utc"] = datetime.now(timezone.utc).isoformat()
    report["evidence_files"] = {str(p.relative_to(output)): dict(bytes=p.stat().st_size, sha256=sha(p))
                                for p in sorted(output.rglob("*")) if p.is_file() and p != report_path}
    dump(report_path, report)
    print(json.dumps({k: report[k] for k in ("status", "contracts_run", "all_contracts_passed", "windows_portability_verified")}, indent=2))
    return 0 if report["all_contracts_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
