"""Run an archived script without shadowing Python's native select module."""
from pathlib import Path
import runpy
import select  # Load the native extension before adding the historical source directory.
import sys


if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python scripts/run_baseline.py PATH/TO/SCRIPT.py [args]')
    script = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = [str(script), *sys.argv[2:]]
    sys.path.insert(0, str(script.parent))
    runpy.run_path(str(script), run_name='__main__')
