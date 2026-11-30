"""Resolve the intended v12 runner without changing any locked source file."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys,importlib.util,runpy
sys.dont_write_bytecode=True
from pathlib import Path
HERE=Path(__file__).resolve().parents[1]
assert len(sys.argv)==2 and sys.argv[1] in ('verify_replay.py','build_report.py')
target=HERE/sys.argv[1]
sys.path.insert(0,str(HERE))
# Bind local analysis before inherited imports add historical directories.
import analysis
import methods
spec=importlib.util.spec_from_file_location('device_v12_reporting_runner',HERE/'run.py')
runner=importlib.util.module_from_spec(spec);sys.modules[spec.name]=runner;spec.loader.exec_module(runner)
sys.modules['run']=runner
sys.argv=[str(target)]
runpy.run_path(str(target),run_name='__main__')
