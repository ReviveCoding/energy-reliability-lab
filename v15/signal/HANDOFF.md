# SignalForge-QX-Acquire v15 handoff

## Outcome

Both component-specific policies were implemented and evaluated. Neither qualified under the corrected selection rule at any delay. The frozen candidate is therefore the exact v14 policy for delays 0, 24 and 96. This is not a new performance improvement over v14. The deployment default remains v12 because the original practical and wrong-stop gates fail.

## Primary final evidence

| Delay | Candidate J | v12 J | Difference | 95% pointwise CI | Holm p | W/T/L |
|---:|---:|---:|---:|---|---:|---|
| 0 | 1.0895506883 | 1.0900585008 | -0.0005078125 | [-0.0007594279, -0.0002561971] | 0.00036402652 | 12/12/0 |
| 24 | 1.0986572793 | 1.0996942536 | -0.0010369743 | [-0.0023457972, 0.0002718486] | 0.11482433 | 16/2/6 |
| 96 | 1.1182848825 | 1.1191182158 | -0.0008333333 | [-0.0011288259, -0.0005378408] | 1.2097043e-05 | 15/9/0 |

The table contains 24 seed means per delay, each over ten operator/world cells. Three primary references per delay form three separate Holm3 families. Raw trajectories, delay rows and repeated wrappers do not increase n. Final `component_safe` and frozen `voi_safe` agree exactly in all 720 paired case/delay records and all saved metric columns.

## Changed algorithm

The new model predicts certification/selection, fitting, waiting and label-cost differences in separate observable neighbor spaces. The four offline targets telescope to the original J difference. Whole-seed exclusions are used in all inner-probe rollouts. The guarded variant applies a working seed-cluster uncertainty penalty; neither variant changes the inherited certificate. All original strong comparators are saved, including fixed-certified, fixed-supervised, no-query and latency ablations.

## Pre-final correction

Source review found arithmetic RNG aliases between initial development/operator1 and selection/operator0 historical law/p0 banks. The initial files remain in `artifacts/v15/signal/initial_arithmetic_rng_diagnostic/`. They are diagnostic only. Fixed phase offsets of 10^12, 2*10^12 and 3*10^12 separate corrected development, selection and final generation; debug uses 9*10^12. All corrected training and selection were rerun before the final lock. Algorithms, candidate set, selection criteria and promotion thresholds were unchanged. `GENERATOR_CORRECTION.md` records the exact cause and correction.

## Tests and source lock

13 contract tests passed before lock, including whole-seed support, effective RNG namespace separation, future/risk/identity poisoning, unpurchased-prefix poisoning, fixed-candidate fitting independence, paid timing/cost accounting, and exact frozen v14 model bytes. Physical project owner independently reviewed the changed boundaries and found no blocker. The independent verifier reconstructed every saved path objective and all nine primary contrasts without importing the controller.

Lock SHA256: `a0a3c9cb742ae24229069e45fbac1acada3ccb1b08e546a2297fb0e632a95991`. Baseline inventory: 762 unchanged frozen files. New final seeds were executed once after this lock.

## Commands and reproducibility

The executed phase order was contracts, corrected development, independent development verification, corrected selection, independent selection verification, contracts, lock, one final run, final independent verification. Use a fresh reproduction copy for these commands; saved final evidence and locks must remain immutable.

```bash
python -B v15/signal/test_contracts.py
python -B v15/signal/run.py development
python -B v15/signal/run.py selection
python -B v15/signal/test_contracts.py
python -B v15/signal/run.py lock
python -B v15/signal/run.py final
python -B v15/signal/verify.py final
```

## Evidence and limitations

Source and model fixtures: `v15/signal/`. All raw cases, per-seed tables, traces, paid audit rows, initial diagnostic runs and manifests: `artifacts/v15/signal/`. Final statistical evidence: `final/independent_verification.json`. Exact v13 replay remains unavailable. The original strict wrong-stop rule can fail at a floor of zero; it was not relaxed. No final result was used to choose a different component policy.
