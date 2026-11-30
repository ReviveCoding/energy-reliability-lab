# Change plan: MarketForge-QTR-Energy v14 baseline-anchored residual Hedge

## Problem
The v13 global guard recovered only part of the residual endpoint benefit. The new method uses matured forecast errors rather than a hard scalar gate. The original v13 archive is unavailable; its replay is pending, while the bundled v12 global-guard implementation is an explicitly named comparator.

## Locked baseline
Import baseline/v12/market/methods.py without edits. Preserve v11 input, full legacy, early legacy (the exact zero-correction action), raw residual endpoint, v12 global/recent guards and matched direct-target HGB. The upstream bank retains 51,200 updates; direct/residual HGB retain identical rows, path weights, 3 leaves and 64 iterations.

## Proposed algorithm
Four fixed experts: full legacy, v11 input, raw residual endpoint, residual endpoint plus a causal low-dimensional state bias. Bias is the median of the latest 32 matured residual errors and is clipped by a gate-only scale. Compare exponential weights, fixed-share weights, and fixed-share state weights partially pooled toward global weights. A 0.20 full-legacy weight floor and exact full-legacy fallback are permanent. Eta candidates are 0.02 and 0.10; share is either 0 or 0.01; state pooling has 64 origin pseudo-counts. These choices are locked before development results. Use gate-partition MAE for fixed error normalization, never future test labels.

## Information available at decision time
Predictions, current available feature-state and elapsed timestamp; final outcome of issue j only when origin[j]+horizon_steps <= current clock. Four availability paths share one target and are not independent observations. Recent correction uses matured errors only. No scenario/domain name is used in the controller. Runtime nonfinite predictions return unchanged full legacy.

## Files to change
Only plans/v14-market-residual-hedge.md, v14/market/* and artifacts/v14/market/*.

## Files that must not change
All baseline/, evidence/, common scientific contracts, registered seeds and other project files.

## Unit and contract tests
Delayed-label poisoning; full-prefix invariance; exact prior/floor/convexity and zero-action fallback; state isolation and pooled global update; no unavailable feature read in new controller; normalized losses finite; low-dimensional correction uses matured errors; matched direct/residual budget and inputs inherited and independently asserted; protocol/source/seed lock refusal; duplicate final-run refusal.

## Development experiment
All eight registered development seeds, three existing Tetouan zones, full unmodified baseline sample/training budget. Diagnostics use native source power units, whose physical scaling is unspecified. These zones are previously exposed development domains, not new external evidence. Run all six locked Hedge candidates on the same saved baseline forecasts. Save per-seed/domain/state losses, weight paths, event times, transition recovery and timings.

## Selection rule
All eight separate registered selection seeds, same development domains, exact same candidates. Minimize lexicographically: maximum positive domain/state harm above 1% relative to v11 input; equal-zone, equal-seed MAE ratio versus v11 input; fixed ordered candidate id. This selection is development-only. Preserve the chosen model regardless of final outcome.

## Protocol lock contents
Code/adapter hashes, immutable baseline manifest digest, data fingerprints and provenance, candidate/selection JSON, seed registry, Python/dependency versions, statistical family, units, all eligibility gates, timestamps and external boundary rules. Final execution is single-use with an exclusive receipt; no rerun can silently replace it.

## Final comparison family
Two primary paired contrasts, selected Hedge versus v11 input and raw residual endpoint. Domains are averaged inside computational seeds, with household count separately reported. Save pointwise intervals, two-sided paired t and Holm corrections, exact sign and W/T/L. Per-domain/state harm is a separate required gate. Strong legacy, direct-HGB and other fixed variants remain descriptive comparators.

## Practical promotion gates
Unchanged: >=0.5% MAE improvement versus v11 input; <=0.1% relative harm versus raw residual; Holm p<0.05; no registered domain/state harm >1%; matched direct-HGB and external domain count. All gates required. New OPSD sites are a proposed independent source; no final seeds may run until the external adapter, timestamp/target interpretation, imputation exclusions and source license are locked before target inspection. If fresh source cannot be validated, promotion is NOT VERIFIED and only dev/selection diagnostics run.

## Leakage and cost risks
Publisher interpolation may leak future measurement into histories; reject marked values, use causal history fill only and exclude interpolated target intervals. New external hourly energy must not be expanded into fictional 10-minute observations. Baseline forecast fitting is shared and charged equally; candidate overhead measured separately. No cost-saving or generalization claim from training seeds alone.

## Rollback/fallback behavior
Retain the research default v11 input unless all promotion gates pass. Full legacy and exact early zero-correction remain explicit alternatives throughout. Unavailable original v13 source stays pending.

## Expected artifacts
Raw per-seed/domain/state rows, source/dependency/protocol locks, model-budget receipts, weights and maturity ledgers, independent comparisons, development-only or final decision, baseline preservation check and reproduction commands.

## External contract fixed before values or performance inspection
The parent obtained the OPSD household_data 2020-04-15 publisher archive and its official processing notebook. The hourly file contains the last cumulative kWh reading in each bucket. Derive adjacent increments, require both endpoints to be observed and unmarked, reject negative resets, and release the next-hour label at bucket start plus one hour. Fixed UTC calendar partitions are 2016 training, 2017 validation, 2018 held-out. Before opening values, register residential1 through residential6 in order, requiring at least 1,000 valid feature/target origins in every partition. The quality-only audit selected residential5 and residential6 with 5,962 and 2,351 eligible held-out origins; no held-out losses or target descriptive statistics were inspected. The exact source hash, eligibility receipt and adapter semantics are saved beside the code.

Use the hourly adapter's same 14 raw household features, 16 network features and 19 residual/direct HGB features, with five fixed auxiliary slots. Tetouan has 13 raw, 15 network and 18 HGB features, inherited from its original adapter. Comparators within each domain receive identical features, rows, weights and HGB budget. Physical units on the external track are kWh per next hour. Retain original timestamps across invalid intervals, compute lagged histories on a complete UTC grid, and use only causal forward filling of input histories. Never fill targets. Public sensor availability is simulated rather than a publication-release archive.

Only two sites meet the fixed rule. TwinResolve-Interval may use these same sites with explicit cross-project population dependence; no claim of additional independent replication is made. All 16 final seeds remain unused until source/selection/protocol locks and parent review. The independent statistical unit is a paired computational seed after averaging these two sites, with the household count stated separately. Pointwise two-sided t intervals and tests are on native paired differences; percentage improvement is the ratio of overall mean seed losses. Holm covers both primary contrasts, and both significance checks plus all practical gates must pass. Domain and domain/state harm are checked against both v11 input and the raw residual endpoint.
