# v13 targeted experiments reproduction

These experiments extend the v12 bundle. Extract the three v12 code/result archives into one common `energy_method_lab` directory, then overlay the `v13` directory from this package. All commands run from the `energy_method_lab` root with Python bytecode disabled and BLAS/OpenMP threads set to 1.

- Device: `python -B v13/deviceguard/experiment.py` in a clean copy. Existing `experiment_results` must be moved first.
- Market: `python -B v13/market/run.py --mode final` in a clean copy.
- Signal: `python -B v13/signal/experiment.py` in a clean copy.
- Physical: `python -B v13/physical/run.py --phase development`, then `--phase final`.
- Twin: `python -B v13/twinresolve/run.py --mode development`, then `--mode final`.

The delivered result folders are read-only evidence. Replays of the same seeds are implementation checks, not additional statistical samples.
