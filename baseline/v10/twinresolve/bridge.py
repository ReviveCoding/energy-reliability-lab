"""Version-pinned, read-only imports; never writes into older experiments."""
from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'v8/twinresolve'
sys.path.insert(0, str(PARENT))
import reference
import oracle

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

baseline = load('twin_v8_methods_readonly_v10', PARENT/'methods.py')
v2, v3, v4, v5 = reference.v2, reference.v3, reference.v4, reference.v5
future9 = load('twin_v9_future_readonly_v10', ROOT/'v9/twinresolve/future.py')
external9 = load('twin_v9_external_readonly_v10', ROOT/'v9/twinresolve/external.py')
delayed9 = load('twin_v9_delayed_readonly_v10', ROOT/'v9/twinresolve/delayed_baselines.py')
