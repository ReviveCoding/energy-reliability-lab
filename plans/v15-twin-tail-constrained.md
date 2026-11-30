# TwinResolve-Interval v15: separate tail-constrained correction

## Problem and locked baseline

The v14 delayed four-expert average reduced score but increased the external upper-tail penalty by 4.3021%. A common mixture weight trades one tail against the other and can conceal the harm inside total score. The default remains frozen `latent_direct`. Retain the exact frozen v12 common/conditional and settled correction endpoints, lower-only and upper-only endpoints, and all eight v14 delayed aggregates, including the chosen EW eta 0.1. Exact v13 source replay remains unavailable and is not reconstructed under its original name.

## Proposed algorithm and fixed candidate set

Fit the same frozen direct predictor and global offset candidate. Store every candidate endpoint when originally issued. At each 24-hour update, use only observed targets whose original issue is at least 24 hours old. Maintain the last 144 eligible observed issues and require 48. For each endpoint independently, minimize the empirical endpoint contribution to interval score along a continuous direct-to-candidate convex path, with correction fraction at most 0.5. This is continuous one-dimensional convex minimization, not a new lower/upper correction grid.

For both the 48- and 144-observation windows, constrain the corresponding empirical tail penalty to be no larger than direct. Require positive endpoint score gain after a fixed margin of 0.00125 times the window's direct interval score. The margin, 24-hour refit cadence, 48/144 histories, and 0.5 correction limit are fixed before development. A failing endpoint gets zero correction independently of the other. The empirical constraints are past-data gates and are not future risk or coverage guarantees.

Three fixed candidates isolate the mechanism:

1. `tail_separate`: optimize and gate lower and upper endpoints independently.
2. `tail_outward`: additionally clip the proposed lower endpoint downward and upper endpoint upward relative to direct. This guarantees pointwise nonincrease of either tail penalty relative to the same direct interval, while width can increase and total score can worsen.
3. `tail_lower_only`: use the same constrained lower-endpoint rule and keep the upper endpoint exactly direct.

First 120 scored issues remain direct. If independently mixed endpoints cross, shrink both changes toward direct by a common factor until valid ordering is restored. Nonnegative support is retained for energy targets. Direct remains available at every issue and retains at least half the endpoint interpolation weight.

## Information boundary

Online state sees issued direct/candidate endpoints and only matured observed targets. No scenario label, latent state, future final value, post-shift identifier or unarrived release enters the new gate. The inherited direct predictor may use provisional releases at their frozen 2- and 8-hour clocks. Every loss in the new selection history uses the original issued endpoint, never refitted retrospective predictions. Missing targets preserve the full calendar clock and are skipped without fill.

## Files changed and preserved

New source: `v15/twin/{methods,external,run,verify,test_contracts,test_verifier}.py` plus project documentation. New artifacts: `artifacts/v15/twin/`. Shared registry and external contract are read from `config/v15_seed_registry.json` and `config/v15_external_contract.json`. All prior-version source, locks, results and reports remain byte-identical.

## Data and seeds

Use the 12 development, 12 selection, 24 final seeds, and separate debug seeds registered for Twin v15. Controlled tracks retain rho 0, 0.8 and 0.95; 600 calibration values, 24 warmup issues and 600 scored issues; independent and release-bias-shift scenarios. The common performance-blind external contract selects OPSD residential3 and residential4. Base HGB fitting stops 624 hours before 2016-07-01, development/selection use 2016H2, and final uses 2017H1 after the lock. Calibration is the preceding 600 hours separated by 24 warmup hours. The same fitted model bytes are reused for final. Both final calendar halves must have the registered observed-target support. Two households are two populations; release seeds are not extra households. Real targets and simulated revision clocks remain explicitly distinguished.

## Selection rule

Run all fixed candidates on development. A candidate is eligible when each track's full score is no worse than direct, both tail penalties are within 1%, and first-120/later scores are within 1%. Choose the eligible candidate with the lowest equal-track mean relative score; deterministic ties favor outward, lower-only, then separate. If none is eligible, freeze the minimum-score candidate for diagnostic final evaluation and keep direct as default. Selection seeds validate the fixed choice and do not trigger retuning. Freeze code, parameters, dependencies, input hashes, model bytes, seeds, statistics and this plan before final.

## Final estimand, family and promotion

Use one mean per independent simulation/release seed after equal averaging of condition and release scenario within a track. The primary Holm family contains selected versus latent direct on controlled and external tracks. Preserve every existing promotion requirement: at least 0.5% mean score improvement on both tracks; both Holm-adjusted paired t p values below .05; both family-adjusted practical upper bounds below zero; no lower or upper tail penalty increase above 1%; first-120 and later score harm within 1%; valid timing/support and fallback. Pointwise confidence intervals and exact sign tests are also saved. The practical simultaneous bound uses two-sided family-Bonferroni 95% for the two tracks. Mechanism diagnostics compare selected versus frozen v14 EW, separate versus outward, lower-only versus separate, and v12 common versus direct in one eight-contrast family. Diagnostics cannot replace the fixed selected primary candidate.

## Contract tests and verification

Test future-final poisoning, inherited release timing, original-issue candidate poisoning, no provisional reads in the new gate, missing-target clock preservation, one maturity update per observed issue, independent endpoint decisions, direct fallback, interval-crossing repair, direct fraction, outward pointwise tail monotonicity, input-only feature fill, and cumulative meter endpoint masks. Replay exact frozen baselines on debug seeds only. Independently recompute every saved original score, phase metric, mature-update ledger and primary contrast without importing runtime modules. Deliberately remove required cells in verifier tests to ensure incomplete evidence fails rather than silently averages away. Save optimizer status and do not claim convergence of unsuccessful inherited offset fits.

## Expected artifacts and fallback

Separate development/selection/final receipts, per-seed and phase rows, raw issued bounds, endpoint weights and gate diagnostics, source/protocol lock, contract tests, independent comparisons and gate decisions, claims, manifest and handoff. Final executes once only after root readiness review. If any gate fails, retain latent direct; the new implementation and failure analysis remain reproducible.
