#!/usr/bin/env python3
"""Compare an independently completed output and persist verification evidence."""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
VERIFY=ROOT.parent/"verification"
REPRO=VERIFY/"market_signal"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    original=json.loads((ROOT/"results"/"results.json").read_text())
    reproduced=json.loads((REPRO/"results.json").read_text())
    checks={}
    for project,keys in (("market",["dataset","seed","method"]),("signal",["scenario","seed","method"])):
        a_path=ROOT/"results"/f"{project}_rows.csv"
        b_path=REPRO/f"{project}_rows.csv"
        a=pd.read_csv(a_path).sort_values(keys).reset_index(drop=True)
        b=pd.read_csv(b_path).sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,check_exact=False,rtol=1e-10,atol=1e-12)
        differences=[]
        for column in a.select_dtypes(include=[np.number]).columns:
            av,bv=a[column].to_numpy(float),b[column].to_numpy(float)
            finite=np.isfinite(av)&np.isfinite(bv)
            if finite.any():
                differences.append(float(np.max(np.abs(av[finite]-bv[finite]))))
        checks[project]={"equal_within_tolerance":True,"rtol":1e-10,"atol":1e-12,
            "rows_original":len(a),"rows_reproduced":len(b),
            "columns":list(a.columns),"maximum_absolute_numeric_difference":max(differences,default=0.),
            "original_file":str(a_path),"reproduced_file":str(b_path),
            "original_sha256":sha(a_path),"reproduced_sha256":sha(b_path),
            "byte_identical":sha(a_path)==sha(b_path)}
    command_results=[]
    for name,command in (
        ("tests",[sys.executable,"-B","test_methods.py"]),
        ("invariants",[sys.executable,"-B","audit_results.py","--results",str(REPRO/"results.json")])):
        start=time.perf_counter()
        run=subprocess.run(command,cwd=ROOT,text=True,capture_output=True,env=os.environ.copy())
        elapsed=time.perf_counter()-start
        log=REPRO/f"{name}_verification.log"
        log.write_text(run.stdout+run.stderr)
        command_results.append({"name":name,"command":command,"working_directory":str(ROOT),
            "exit_code":run.returncode,"duration_seconds":elapsed,"log":str(log),"log_sha256":sha(log)})
        if run.returncode:
            raise RuntimeError(f"{name} verification failed; see {log}")
    assert original["protocol_lock"]==reproduced["protocol_lock"]
    assert original["v1_dependency_sha256"]==reproduced["v1_dependency_sha256"]
    assert original["seeds"]==reproduced["seeds"]
    assert original["market"]["metadata"]["uci_appliances"]["data_sha256"]==reproduced["market"]["metadata"]["uci_appliances"]["data_sha256"]
    record={"status":"passed","verification_time_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope":"Independent full model fitting run; both per-seed metric/selection tables compared. Per-origin arrays are not persisted.",
        "reproduction_command":[sys.executable,"-B","run.py","--output",str(REPRO)],
        "working_directory":str(ROOT),
        "environment":{"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"},
        "original_run_seconds":original["elapsed_seconds"],"reproduced_run_seconds":reproduced["elapsed_seconds"],
        "seeds":reproduced["seeds"],"synthetic_seed_offset":reproduced["synthetic_seed_offset"],
        "protocol_lock":reproduced["protocol_lock"],"v1_dependency_sha256":reproduced["v1_dependency_sha256"],
        "original_executed_code_sha256":original["code_sha256"],
        "reproduced_executed_code_sha256":reproduced["code_sha256"],
        "verification_script_sha256":sha(Path(__file__)),
        "data_sha256":reproduced["market"]["metadata"]["uci_appliances"]["data_sha256"],
        "table_comparisons":checks,"verification_commands":command_results,
        "invariant_results":json.loads((REPRO/"audit_checks.json").read_text()),
        "metadata_correction":json.loads((ROOT/"metadata_corrections.json").read_text()),
        "algorithm_protocol_predictions_changed":False}
    target=VERIFY/"market_signal_verification.json"
    target.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps({"status":"passed","file":str(target),
        "market_rows":checks["market"]["rows_reproduced"],"signal_rows":checks["signal"]["rows_reproduced"],
        "maximum_absolute_numeric_difference":max(c["maximum_absolute_numeric_difference"] for c in checks.values()),
        "table_bytes_identical":all(c["byte_identical"] for c in checks.values()),
        "reproduced_run_seconds":reproduced["elapsed_seconds"]},indent=2))


if __name__=="__main__":
    main()
