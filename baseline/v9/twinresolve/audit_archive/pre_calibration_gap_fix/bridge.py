"""Read-only, version-pinned TwinResolve v8 dependencies."""
from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[2]
PARENT = ROOT / 'v8/twinresolve'
sys.path.insert(0, str(PARENT))
import reference as reference
import oracle as oracle
spec = importlib.util.spec_from_file_location('twin_v8_methods_readonly_v9', PARENT/'methods.py')
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
spec.loader.exec_module(baseline)
v2, v3, v4 = reference.v2, reference.v3, reference.v4

