# PhysicalTwin v11 reproduction

Use the restored energy_method_lab directory with v4/v5/v8/v9/v10 dependencies intact. CPU only, one numerical thread. Existing final files are immutable; execute refuses to overwrite them.

```bash
cd v11/physical
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -B run.py --phase reproduce
```

The recorded independent-process verification used `--phase reproduce_first`, reproducing the first final performance seed and all calibration trials. The full `--phase reproduce` run was subsequently completed: all16 performance seeds and all calibration trials, with every non-runtime output byte-identical. See FULL_REPLAY_VERIFICATION.json. The single-seed summary is not an inferential result; retain it only as a diagnostic trace. Do not overwrite development, SELECTED_PARAMETERS.json, protocol_lock.json or final results.

The development run used `--phase development`, then `verify.py --phase pre`, then `run.py --phase lock`, then `run.py --phase final`. Code, protocol, prior selection and frozen dependencies were locked before final evaluation. `verify.py --phase final` checks final data and the recorded first-seed replay. `report.py` only derives decisions and reports from locked results.

Raw performance: results/per_seed.csv. Per-policy acquisition IDs: results/policy_footprints.csv.gz. Actual shared measurements: results/query_ledger.csv.gz. Pre-audit fitted models: results/model_locks/. Certificate diagnostics: results/certificates.csv and candidate_bounds.csv. Independent adverse/zero/beneficial geometry trials: results/calibration_trials.csv.gz. Final comparisons: results/primary_comparisons.csv.

These are simulated battery experiments. No cloud/GPU or hardware measurements were used. Certification is fixed-menu MSE under the declared Gaussian contracts, not a population MAE or physical safety guarantee.

After report.py, run `python -B review/finish_full_replay.py` to verify the full replay and reproduce the final reporting supplement. This post-run reviewer does not modify locked model code or final numerical output.
