# TwinResolve-Interval v15

This experiment implements the separate-tail improvement requested after the v14 analysis. Scientific source and all old comparisons remain intact. `plans/v15-twin-tail-constrained.md` is the governing project plan; the original promotion margins in `docs/EXPERIMENT_CONTRACT.md` still apply.

## Implementation

`methods.py` imports the frozen v14 expert and baseline implementations read-only. Three new candidates choose independent lower/upper correction fractions on a continuous direct-to-settled-global path, using only targets matured at issue plus 24 hours. Short and long empirical tail constraints and score margins can suppress either endpoint independently. The outward-only ablation additionally guarantees that neither pointwise tail penalty exceeds direct, but it can increase width and worsen total interval score. The selected separate-tail method has empirical past-data constraints and does not inherit that pointwise guarantee.

All fifteen original v14 methods are still evaluated on the new inputs. In particular, `ew_eta0p1` is the frozen v14 selected algorithm. Three new policies make eighteen method labels per stream. There is no new fitted forecasting model or claim of new coverage, risk or regret theory.

## External population and clocks

The integration-owned quality-only contract selects OPSD residential3 and residential4, both excluded from the previous v14 external population. Model fitting uses data before 2016-06-05, development and selection use 2016H2 with different release seeds, and final evaluates 2017H1 with the same fitted model bytes. The final period contains 4344 full calendar hours, including observed outcomes in both release-shift halves. Calibration uses 600 calendar hours ending 24 hours before each evaluation interval.

Hourly targets are differences of clean adjacent cumulative meter values. Publisher-imputed endpoints, resets and missing targets are excluded. No target is filled and no missing clock is removed. Features are the frozen lag-24-or-older construction. Real meter targets are paired with simulated 2-, 8- and 24-hour releases. These are two fixed household populations, also used by Market; the 24 final seeds are conditional simulation/release replicates, not 24 households.

## Commands

From a clean working copy with no generated v15 Twin evidence:

```bash
python -B v15/twin/test_contracts.py
python -B v15/twin/test_verifier.py
python -B v15/twin/run.py smoke
python -B v15/twin/run.py development
python -B v15/twin/verify.py development
python -B v15/twin/run.py selection
python -B v15/twin/verify.py selection
python -B v15/twin/run.py lock
python -B v15/twin/run.py final --confirm-locked-final
python -B v15/twin/verify.py final
```

The runner refuses to overwrite completed phases. `--resume` resumes only completed hash-verified seed checkpoints after an interrupted phase; it does not authorize changing source or rerunning completed samples. The project verifier does not rerun experiments, but it writes derived comparison tables, verification JSON and test logs. Run it in a separate reproduction copy so the delivered archive and its manifest remain unchanged. Any independent full reproduction also belongs in a new copy and is not a new inferential sample. The official source CSV is expected at the sibling `external_opsd/household_data_60min_singleindex.csv`, or can be passed with `--csv`.

## Verification scope

The independent verifier imports no runtime or forecasting implementation. It reconstructs original interval scores, tail penalties, widths, coverage, first-120/later windows, endpoint interpolation, timing and source hashes from raw saved arrays. Its primary family is the two selected-versus-direct contrasts. The independent unit is one seed after equal averaging of condition and scenario within each track. Pointwise t intervals, Holm adjustment, exact sign tests and the two-track family-adjusted practical bound are separate fields.

Optimizer diagnostics retain every inherited offset fit, including unsuccessful exits. Contract success is distinct from statistical promotion. Any failed required gate leaves latent direct as the default.
