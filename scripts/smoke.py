"""Run baseline contract checks on a disposable copy of the historical code."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MARKET_CHECK = """import numpy as np
from methods import conservative_scale
y = np.arange(144, dtype=float)
base = np.tile(y, (4, 1))
for recent in (False, True):
    scale, rows = conservative_scale(base, base + 1, y, np.arange(144),
                                     {'path_probabilities': [.85, .05, .05, .05]}, recent)
    assert scale == 0 and len(rows) == 5
print('v12 residual guard retained its zero-correction endpoint')
"""
TWIN_CHECK = """import json
import numpy as np
from pathlib import Path
from methods import gate_online, interval_scores, v11
assert Path(v11.__file__).resolve() == Path('../../v11/twinresolve/methods.py').resolve()
cfg = json.loads(Path('protocol.json').read_text())
cfg.update(release_lags=[1, 2, 4], warmup_origins=4, exclude_initial_scored=24,
           calibration_minimum=8, gate_minimum=8, gate_windows=[8, 16], gate_block_size=4)
n = 100
base = np.tile([-2., 2.], (n, 1))
other = np.tile([-1., 1.], (n, 1))
y = np.zeros(n)
support = np.full(n, -np.inf)
q, _, log = gate_online(base, other, y, support, cfg, .5)
np.testing.assert_array_equal(q[:50], base[:50])
np.testing.assert_array_equal(q[50:], other[50:])
assert all(r['latest_matured_issue'] < 0 or r['latest_matured_issue'] + 4 <= r['clock'] for r in log)
y[70:] = 1e5
alt, _, _ = gate_online(base, other, y, support, cfg, .5)
np.testing.assert_array_equal(q[:70], alt[:70])
print('v12 delayed-gate, fallback, maturity and future-label checks passed')
"""
PROJECTS = {
    'device': [('v12/deviceguard', ['test_methods.py'])],
    'market': [('v11/market', ['test_contracts.py']), ('v12/market', ['-c', MARKET_CHECK])],
    'signal': [('v12/signal', ['verify_v12.py'])],
    'physical': [('v12/physical', ['verify.py', '--phase', 'pre'])],
    'twin': [('v12/twinresolve', ['-c', TWIN_CHECK])],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', nargs='?', choices=['all', *PROJECTS], default='all')
    choice = parser.parse_args().project
    env = dict(os.environ, PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', PYTHONOPTIMIZE='0')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    with tempfile.TemporaryDirectory(prefix='energy-smoke-') as work:
        copy = Path(work) / 'lab'
        shutil.copytree(ROOT / 'baseline', copy)
        for name, commands in PROJECTS.items():
            if choice not in ('all', name):
                continue
            for folder, args in commands:
                command = [sys.executable, '-B', '-X', 'utf8']
                if args[0] != '-c':
                    command.append(str(ROOT / 'scripts/run_baseline.py'))
                subprocess.run([*command, *args], cwd=copy / folder, env=env, check=True)
            print(f'PASS {name}', flush=True)


if __name__ == '__main__':
    main()
