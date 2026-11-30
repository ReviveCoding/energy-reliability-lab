# Reproducibility and verification

## Choose the verification scope

This repository distributes scientific source and compact evidence. Different verification tasks require different inputs.

| Task | Required inputs | What it establishes |
|---|---|---|
| Release integrity | Git checkout or source release, including `manifests/release_files.json` | The distributed file set and recorded digests are consistent |
| Bounded CI | Source checkout, declared CI interpreter, pinned scientific dependencies, included fixtures and compact results | Contract behavior and arithmetic/statistical consistency of distributed evidence |
| Complete archived-evidence audit | Original source package, every raw archive part, model/prediction/ledger files, complete prior-version snapshot | File completeness and the full recorded evidence chain |
| Scientific replay | A separate copy of the authenticated original experiment package, required inputs, registered seeds, recorded runtime | Reproduction under the original protocol |

Neither a clean Git status nor passing bounded CI establishes that absent raw files were checked. A replay is not an independent new sample.

## Scientific environment

The recorded v15 scientific environment is Linux with Python 3.12.14 and the following versions:

| Package | Version |
|---|---|
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| threadpoolctl | 3.6.0 |

Use an isolated environment. The experiments use CPU numerical libraries; a GPU or deep-learning framework is not required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONOPTIMIZE=0
export PYTHONDONTWRITEBYTECODE=1
python -B scripts/verify_release.py
python -B scripts/ci.py --output ../energy-ci-results
```

The interpreter used for exact scientific replay must match the archived environment. Hosted CI pins Linux to Python 3.12.14 and Windows to Python 3.12.10, both x64, with the same scientific package versions. The Windows interpreter is the available pinned binary used for contract portability checks; it does not replace the original Linux scientific runtime. CI accepts Python 3.12 and records the full interpreter version. Using a different patch release for contract checks is a separate compatibility check. Do not run with `-O` or `-OO`; assertions participate in information-boundary and lock validation.

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\python.exe`. Historical Windows contract checks do not establish that a Linux scientific lock can be resumed natively on Windows. Paths and environment fingerprints remain part of the original lock contract.

## What bounded CI checks

The release CI entry point is `scripts/ci.py`. It runs 67 v14 and 94 v15 contract tests, followed by compact primary-statistics checks. It does not start development, selection, calibration, or final performance runs.

The 161 contract tests exercise paid-information accounting, maturity order, preserved references, physical constraints, and other declared behavior. The statistics check recomputes 18 primary contrasts in seven Holm families from distributed seed-level data. CI checks file digests before and after validation. Choose a new output directory outside the checkout for its evidence.

`scripts/verify_release.py` verifies the publication manifest. This manifest is separate from historical experiment manifests. Publication documentation and package structure can change without changing the original experiment record, and the two sets of hashes retain distinct meanings.

## Complete evidence audit

The complete v15 delivery consists of a source package, multiple raw-result archive parts, external source data, and delivery manifests. Project artifact manifests require model checkpoints, prepared inputs, predictions, per-step acquisition records, calibration files, and final receipts in addition to summary CSVs.

The prior-version snapshot contains 2,857 files spanning `baseline/`, `evidence/`, `v14/`, and `artifacts/v14/`. A source-only checkout is not that complete snapshot. Restore the authenticated original research delivery to a separate directory when auditing the original frozen experiment.

In a fully restored audit copy, the archived verification commands are:

```bash
python -B scripts/verify_v15_artifacts.py
python -B scripts/verify_v15_integrated.py --prior-root ../energy-v14-reference
```

`energy-v14-reference` must be a complete preserved v14 snapshot. These tools write integration verification reports in the audit copy. An incomplete-input result is not a complete verification pass.

The integrated statistical audit uses seed-level observations. Rows, time steps, household conditions, calibration draws, and replays are not additional final seeds.

## External data

The v15 Market and Twin methods use the original OPSD household-data CSV. Its default location is a sibling directory named `external_opsd/`.

| File | SHA-256 |
|---|---|
| `household_data_60min_singleindex.csv` | `15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60` |
| `datapackage.json` | `93500241f4bb19f84f2668b100f53ec531e0c7dcbfa5d8759425c1375d588670` |

The runners verify the original CSV digest. Do not re-save or trim the source file. Market supports `--external-source`; Twin supports `--csv` for a different source location. Attribution and processing rules are in [data sources](DATA_SOURCES.md) and the [external contract](../config/v15_external_contract.json).

## Scientific replay

Replay the registered experiment in a separate restored research copy, following [the detailed v15 reproduction procedure](../v15/REPRODUCE.md). That guide records the project-specific stage order and lock locations. It is an archive-reproduction guide, not a command to rerun final experiments in the publication checkout.

Preserve historical inputs and frozen v14 comparators. In particular, `v15/signal/frozen_v14/` and required v14 selection fixtures are experiment inputs, not disposable v15 outputs. A fresh replay needs new generated output directories and locks while the original final record remains unchanged.

Final protocols require development and selection completion, a source/configuration/environment lock, and project-specific validation before the one-time final stage. Resume behavior is not uniform: only use a runner's documented option for an interrupted stage with matching locked inputs. Do not replace a completed final run with a later preferred result.

## Historical evidence limits

The authenticated v13 source/results archive was unavailable when the later executable baseline was assembled. Reports and comparison summaries are retained, but exact v13 replay remains unverified. The expected archive is `energy_methods_v13_targeted_experiments_code_results.zip`, 499,332,561 bytes, SHA-256 `cfede5d7be4969421df491898d5601574a3d47685592e0fea08c8bceb54654d2`.

Some earlier checkpoints contain source, protocols, reports, and validation records without every original raw output in this distribution. Distinguish a preserved result from a result independently recomputed in the current checkout.
