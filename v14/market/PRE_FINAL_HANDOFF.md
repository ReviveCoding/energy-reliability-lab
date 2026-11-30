# MarketForge-QTR-Energy v14 pre-final handoff

## Status and scope
Branch `v14/market` in `/workspace/scratch/ff558324e430/energy_work/worktree-market`. Implementation commit `e7b1414` precedes the registered development/selection runs. The chosen controller is `exponential_eta0.1`; its parameters were selected by the original harm-first rule. All 24 development and 24 selection cases completed at the full inherited training budget. No registered final seed or real OPSD held-out forecast/loss has been evaluated. The default remains `v11_input` pending final evidence.

A separate agent completed a read-only scientific review and found no blocker. It independently recomputed all 14 MAEs in one selection case with zero discrepancy and checked both phase dimensions, selection digest, causal timestamps, matched controls and untouched final receipts.

## Verification
The suite passes 21 tests, including two exclusive/completed receipt subcases. Independent verification reconstructs every saved per-seed and state MAE, checks all 1,508,112 maturity update events in each phase, confirms convex legacy floors, original UTC clocks, mature warm-gate labels, matching HGB features/rows/weights/64 iterations/3 leaves, and all 762 immutable historical files. The synthetic hourly adapter preflight additionally exercised the full 51,200-update upstream with 16 network and 19 HGB features without opening real final data.

After the phase runs, only final-lock safety and independent audit support changed: plan/README hash coverage, a Python-version guard, pre-evaluation baseline digest verification, duplicate-final tests, a warm-gate assertion and extraction of already-saved runtime components. There was no method, adapter, candidate, seed, metric, criterion or selection change. These safety/audit revisions are included in the final source seal.

## Conditional development evidence
The statistical unit is one computational seed after averaging the three previously exposed Tetouan zones. Eight seeds per phase are used. Units are the inherited source-power units, whose physical scaling is unspecified. These post-selection diagnostics do not establish fresh-site performance or confirmatory significance.

| Phase | Reference | Candidate MAE | Reference MAE | Improvement | Difference 95% CI | Holm p | W/T/L |
|---|---|---:|---:|---:|---|---:|---|
| development | v11_input | 558.787844 | 675.932678 | 17.3308% | [-130.770907, -103.518760] | 3.4938574e-07 | 8/0/0 |
| development | residual_endpoint | 558.787844 | 681.851998 | 18.0485% | [-145.737937, -100.390371] | 4.0451122e-06 | 8/0/0 |
| selection | v11_input | 551.811222 | 661.393555 | 16.5684% | [-123.917773, -95.246893] | 7.8436e-07 | 8/0/0 |
| selection | residual_endpoint | 551.811222 | 663.366390 | 16.8165% | [-136.800425, -86.309910] | 1.6004961e-05 | 8/0/0 |

Every declared development domain/state harm check passes versus both v11 input and raw residual. Exact sign p is 0.0078125 in each primary contrast. The independent JSON still reports final promotion NOT VERIFIED because these are previously exposed development domains and not the new external evaluation.

### Preserved selection controls

| Method | Mean selection MAE |
|---|---:|
| legacy_full | 658.145508 |
| legacy_early | 729.275179 |
| v11_input | 661.393555 |
| v11_endpoint | 655.856898 |
| residual_endpoint | 663.366390 |
| residual_global | 663.366390 |
| residual_recent_guard | 662.262715 |
| direct_endpoint | 1379.991383 |
| exponential_eta0.1 | 551.811222 |

### Runtime
Mean full inherited shared-baseline fitting time is 9.0527 s per seed/domain. Selected aggregation overhead is 2.6454 s for 10,479 issued forecasts on each availability path. Mean residual/direct HGB fit times are 0.138574/0.135019 s; prediction times over all rows are 0.296071/0.296251 s. These scopes differ and are reported separately. Independent runs used separate single-thread processes. The matched-HGB control does not imply equal deployed size between the entire expert ensemble and a single direct HGB.

## Reserved fresh-site evaluation
OPSD household_data 2020-04-15, CC-BY-4.0, official publisher archive at https://data.open-power-system-data.org/household_data/2020-04-15/. Source CSV SHA256 is `15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60`. Hourly cumulative kWh readings are differenced only when both endpoints are observed/unmarked and the increment is nonnegative. Release time is bucket start plus one hour. Histories use a complete hourly UTC grid and causal input-only fill; targets are never filled.

The metadata-only calendar rule was fixed before the quality audit: 2016 training, 2017 validation, 2018 held-out; first two residential1..6 sites with at least 1,000 eligible origins in each partition. Only residential5 and residential6 qualified. Their train/validation/test counts are 8,387/8,760/5,962 and 8,038/8,760/2,351 before the extra outer purge. No target descriptive statistics or held-out losses influenced eligibility. No calendar or threshold changed after masks.

The two sites are additional to historical ENERGY data. Final uncertainty uses 16 paired computational seeds after averaging these two sites; it does not create 16 independent household samples. TwinResolve-Interval may use the same two sites, so cross-project outcomes are population-dependent. Availability is simulated and is not a verified publisher-release archive. The three-output network has one log1p energy target and two constant-zero auxiliary target slots, with identical inputs and labels for compared controls.

## Claims and decision rules
Accepted: causal/maturity contracts and matched direct/residual budget pass; the registered controller improves the conditional development diagnostics. Rejected: development evidence alone justifies promotion. NOT VERIFIED: fresh-site performance until the locked final run, original v13 exact replay, general household-population improvement, real-time release behavior and deployment savings.

Every original promotion requirement is retained: at least 0.5% improvement versus v11 input, at most 0.1% harm versus raw residual, the locked two-contrast Holm significance requirement, at most 1% domain/state harm, matched direct HGB and explicitly separate household count. A failed gate retains v11 input.

## Artifacts and commands
Code, plan and compact phase evidence are committed. Full immutable per-case forecasts, weights, transitions, timing ledgers and baseline caches remain in `artifacts/v14/market/`. The final seal records source/protocol/selection/seed/dependency/data hashes. Parent review is required before the one permitted final execution.

```bash
python3 -B start.py --check
python3 -B -m unittest discover -s v14/market -p 'test_*.py' -v
python3 -B v14/market/verify.py --phase development
python3 -B v14/market/verify.py --phase selection
python3 -B v14/market/run.py --seal
```

After parent review, from this worktree:

```bash
python3 -B v14/market/run.py --phase final --confirm-locked-final --external-source ../external_opsd/household_data_60min_singleindex.csv
python3 -B v14/market/verify.py --phase final
```

A completed final run cannot be overwritten. An interrupted final run may resume only under the identical source/protocol lock, reusing verified complete cases; it is not a new statistical sample.

## Seal receipt
Source commit `7cc855115d6eeb0aefccb87077dabdff8483cf24` was sealed at 2026-11-30T11:47:21.736710+00:00. The immutable pre-final lock SHA256 is `7625ace3f80ba0985d1fefe065784ca56db7ced46fd94358c48a2336dfdc57d8`. No final start receipt existed at this readiness checkpoint.
