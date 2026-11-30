# TwinResolve-Interval v14

This branch implements direct-anchored delayed expert aggregation on the exact supplied v12 state-space and correction runtime. The prior research default remains `latent_direct` unless every preregistered gate passes on both controlled and external tracks.

## Implementation

`methods.py` extracts the original latent direct, v12 global common gate and v12 conditional gate without altering their learners. The four expert bank contains direct, common, lower-only and upper-only intervals. The one-sided experts use only an endpoint of the common expert; the other endpoint remains direct. Convex weights preserve interval order and physical nonnegative support.

Persistent weights update only when the final score of a previously issued interval matures24 clocks later. The initial learner prior is[.7,.1,.1,.1]; a50% direct mixture guarantees a direct weight of at least.5 at every issue. Exponential weighting, fixed share(.01), and fixed share with temporary provisional-release hints are compared at rates.03 and.1. Clipped update scores are divided by a calibration-only scale and capped at10. The unclipped fixed-share variants are diagnostics. The evaluated score is always the original interval score at alpha.2.

Hints read only already released measurements at lags2 and8, replace rather than duplicate an earlier stage, and disappear at final maturity. Hints cannot write to the final-feedback ledger. The implementation is an empirical engineering combination and does not claim a new regret or conformal coverage guarantee.

## Evaluation scope

Controlled evaluation keeps the original600 calibration labels,24 warmup hours,600 scored hours, three latent correlations and two release scenarios. External evaluation uses native kWh from OPSD residential5 and residential6. The quality-only eligibility rule was fixed in the Market branch; these same two households are used by both projects and must not be counted twice as independent domain evidence.

The fixed HGB predictor uses the original v10 implementation and hyperparameters. It trains on2016 before the last624 calendar hours. The calibration residuals use600 hours before a24-hour initialization gap. Development/selection use all8760 hours of2017; final uses all8760 hours of2018. The exact2016 fitted model is reused in final. Missing, imputed, and reset increments are excluded from targets without compressing the calendar. Predictor features use only target origins24 hours or older. The meter itself is available after one completed hour, but provisional/final releases are simulated at2/8/24 hours for this delayed-feedback experiment.

The statistical unit is a registered simulation/release seed after equal averaging over its conditions. There are two external households, not16; external p values condition on their fixed target sequences and models. The primary family contains selected-versus-direct on the controlled and external tracks. The separate eight-test mechanism family evaluates fixed share, hints, clipping, and the v12 common correction.

## Reproduction

Run from the repository root, with the versioned dependency set already installed. The programs enforce one BLAS/OMP/MKL/NUMEXPR thread.

```bash
python3 -B start.py --check
python3 -B v14/twin/test_contracts.py
python3 -B v14/twin/run.py smoke
python3 -B v14/twin/run.py development
python3 -B v14/twin/verify.py development
python3 -B v14/twin/run.py selection
python3 -B v14/twin/verify.py selection
python3 -B v14/twin/run.py lock
```

The source CSV defaults to the sibling `external_opsd/household_data_60min_singleindex.csv`. A different path may be supplied with `--csv`; the exact sealed SHA256 must still match. Timestamp-only inspection determines how many rows precede2018 before any meter column is loaded during development.

After independent readiness review, the once-only final commands are:

```bash
python3 -B start.py --check
python3 -B v14/twin/run.py final --confirm-locked-final
python3 -B v14/twin/verify.py final
```

An existing completed stage cannot be overwritten or repeated. `--resume` skips only complete, matching hashed checkpoints and refuses an incomplete seed. Source/protocol/environment changes invalidate resumption and final authorization. A failed run must be preserved and reviewed.

## Artifacts and interpretation

`artifacts/v14/twin/` contains preparation metadata/model hashes, individual stream NPZ files with issued intervals and all weight paths, final-release ledgers, optimizer/gate diagnostics, per-seed and phase metrics, candidate selection, statistical contrasts and checksums. The independent verifier imports no experiment runtime and reconstructs original scores and timing from the saved arrays.

Promotion requires>=.5% improvement and Holm p<.05 on both tracks, simultaneous practical bounds below zero, lower/upper penalty harm<=1%, first120/later score harm<=1%, and every validity check. Width and absolute coverage error remain reported diagnostics. Failure retains direct. The supplied v13 report is historical evidence; exact v13 replay remains unavailable because its original source archive was not supplied.
