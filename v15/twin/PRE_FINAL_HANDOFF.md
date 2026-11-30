# TwinResolve-Interval v15 pre-final readiness

Branch: `v15/twin`. Worktree: `/workspace/scratch/ff558324e430/energy_work/worktree-v15-twin`. Scientific implementation commit: `5a72021`. Source was unchanged throughout development, selection and protocol lock. New documentation records the lock scope and peer review without modifying scientific source.

## Completed implementation and checks

The continuous separate lower/upper correction, outward-only and lower-only variants are implemented and exercised. All 15 frozen v14 comparison methods remain, including the old chosen EW eta 0.1. Runtime contracts passed 19 tests; the independent verifier passed 3 missing-evidence tests. Market's owner reviewed the mathematical decomposition, causal history and interval repair without finding a blocker.

The 12 development and 12 selection seeds each produced 120 streams and 2160 method-level rows. Independent reconstruction verified every original metric, required phase, convex endpoint identity, gate history and maturity record, including 2,294,424 delayed updates per phase across the 11 aggregation algorithms. This is a ledger count, not the inferential sample size. All 762 frozen baseline files passed the standard source check. A separate snapshot check found all 1121 prior-version files present in this worktree unchanged.

## Fixed selection and pre-final evidence

The prespecified development rule selected `tail_separate`; all three candidates passed the development nonharm screen. Selection did not change that choice.

| Phase | Track | Relative score change versus direct | Holm p | Interpretation |
|---|---|---:|---:|---|
| Development | Controlled | -0.0662083% | 0.0493383 | Below required 0.5% practical improvement |
| Development | External | -5.8216419% | 7.71209e-25 | Score, tail and phase screens passed |
| Selection | Controlled | -0.0517068% | 0.213234 | Practical and significance gates not met |
| Selection | External | -5.8285724% | 1.68549e-28 | Score, tail and phase screens passed |

External development lower/upper penalties changed -21.4973%/-2.78423%; selection changed -21.4979%/-2.83670%. These are conditional results on the permitted 2016H2 households, not final evidence. The default remains latent direct and no promotion is asserted.

There were 19 unsuccessful inherited offset optimizer exits across smoke, development and selection, all residential4 common-offset status 2 at iteration 0. Their saved objective remained finite and better than the zero-offset objective. The frozen implementation and every failure record were retained. No global optimizer convergence or absence of numerical sensitivity is claimed.

## Data and final seal

The shared source/eligibility contract fixes residential3 and residential4, base training before 2016-06-05, development/selection 2016H2 and final 2017H1. It is a new household population relative to v14 with past household-specific fitting, not zero-shot prediction. The two households are shared with Market and must not be counted twice as independent populations. Revision clocks are simulated.

`artifacts/v15/twin/protocol_lock.json` SHA256:

`b4ec67f8a219b37ea044a42702cd4fb25812fc7a2734d5ea809e3c91952e6179`

At this readiness snapshot, neither `final/` nor `prepared_final/` exists. The lock fixes the source, selected candidate, environment, two-track primary family, three fixed candidate variants, 24 final seeds, external contract and trained development model bytes. `READINESS_MANIFEST.json` preserves the complete pre-final inventory.

After root reviews readiness, the authorized once-only command is:

```bash
python -B v15/twin/run.py final --confirm-locked-final
python -B v15/twin/verify.py final
```

No final result may change the selected candidate, tail constraints, practical margins or family. Exact v13 source replay remains NOT VERIFIED. Full reproduction instructions and the distinction between pointwise outward-tail monotonicity and empirical constraints are in `README.md` and `LOCK_SCOPE.md`.
