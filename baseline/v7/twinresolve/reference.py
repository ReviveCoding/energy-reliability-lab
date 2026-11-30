"""Read-only v6/v5 reference modules. No parent module is edited."""
from pathlib import Path
import importlib.util
import sys

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tails = load("twin_v6_tails_readonly_v7", ROOT / "v6/twinresolve/tails.py")
# The frozen v6 module imports its local tails by this name.
sys.modules["tails"] = tails
v6 = load("twin_v6_methods_readonly_v7", ROOT / "v6/twinresolve/methods.py")
v5, v4, v3, v2, original = v6.v5, v6.v4, v6.v3, v6.v2, v6.original
IssuedMixture, SignedLedger = v5.IssuedMixture, v5.SignedLedger
