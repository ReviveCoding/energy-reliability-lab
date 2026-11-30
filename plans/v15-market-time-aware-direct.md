# MarketForge-QTR-Energy v15: direct experts and physical-time adaptation

## Problem and hypothesis

The locked v14 result did not transfer from Tetouan to the two external households. The matched direct HGB, excluded from the v14 expert pool, outperformed the residual endpoint on both external households. A 32-origin recent correction represented 5 hours 20 minutes on Tetouan and 32 hours on OPSD. These are hypotheses from prior evidence, not new v15 samples. v15 tests adding the already budget-matched direct endpoint and defining forgetting, feedback mass and recent correction in physical hours.

This plan precedes every v15 scientific source edit. No prior source or result is modified. The root integration plan authorizes v15 paths despite the historical AGENTS startup text naming v14.

## Locked baseline and scope

Use the callable frozen `baseline/v12/market/methods.py` and its original v11/v9 lineage. Retain full and early legacy, v11 input and endpoint, raw residual and direct HGB endpoints, global and recent residual guards. Retain the exact frozen `v14/market/methods.py` exponential eta 0.1 algorithm on every newly fitted case, under the name `v14_selected`; do not count prior v14 outcomes as new data. Exact v13 replay remains NOT VERIFIED.

The research default remains v11 input. Matched HGB means identical features, fit rows, weights, 3 leaves and 64 iterations within a domain. The deployed multi-expert system has greater total model capacity than one HGB, which will be reported. No new fitted forecasting model is added beyond the already mandatory direct/residual comparison.

## Proposed algorithm and finite candidate set

Five experts are full legacy, v11 input, raw residual endpoint, matched direct endpoint, and raw residual plus one state-specific recent median error. Prior probabilities are `[0.30,0.30,0.15,0.20,0.05]`; the legacy floor remains 0.20. Recent errors expire 24 physical hours after target maturity. Their median is clipped to one gate-only raw MAE scale. An empty recent history produces exact zero correction. Forecasts are nonnegative.

Two and only two promotable candidates are registered before outcome evaluation:

1. `time_direct_h24`: discounted loss half-life 24 hours.
2. `time_direct_h168`: discounted loss half-life 168 hours.

Both use eta 0.1 per unit of normalized loss-hour, 24-hour recent memory and the same prior/floor. For half-life H and lambda=log(2)/H, advance the accumulated expert losses by exp(-lambda times actual elapsed hours). At a matured origin, add `(1-exp(-lambda times native issue interval))/lambda` times its clipped, path-weighted issued loss. Missing intervals contribute no fabricated losses or extra feedback mass; elapsed gaps still age existing evidence. The native interval is 1/6 hour for Tetouan and 1 hour for OPSD. Process releases chronologically even if multiple labels become available before the next valid forecast. Issue before reading its unexpired target.

Two descriptive, nonselectable ablations separate mechanisms: `origin_direct` has the same five experts and prior but v14-style per-origin cumulative updates and a 32-origin recent memory; `time_residual_h168` removes direct from the pool, uses the original four-expert prior, and applies v15 physical-time updates and memory. They do not enter candidate selection or the primary test family. All baselines and ablations remain reported even when unfavorable.

## Decision-time information

Only original available input paths, fixed past-trained predictions, matured issued errors, issue clocks and published availability-state flags are used. One origin contributes one path-probability-weighted update after its complete one-hour forecast horizon. State-specific bias uses only matured raw errors. Gate labels are earlier than the first evaluation issue; they set the normalization scale and warm recent bias, but do not train the new Hedge weights. Historical gate outcomes that are older than the 24-hour memory cannot survive a long gap. No scenario identity, future target, final score or later availability event enters a decision.

This retains the original fixed four-view evaluation: path-weighted feedback includes the four issued counterfactual availability views sharing one observed target. It is not a guarantee for a deployed learner that observes only a single live path. An inactive direct column in the no-direct ablation cannot trigger the active-expert fallback.

## Data contract and splits

The integration-owned `config/v15_external_contract.json` and `config/v15_external_eligibility.json` select previously unused OPSD residential3 and residential4 using quality counts only. Their contract digest is `fe8c092ed942cde2a73e94694189f803ed1bf7c8398c7a7cddc11c6aa1c7d756`. Use 2016H1 past training, 2016H2 permitted development/selection evaluation, and 2017H1 once-only final evaluation. This is a temporal holdout after household-specific past fitting, not zero-shot household generalization. Market and Twin share the two populations and are not independent population replications.

The inherited learner needs separate network-training and subsequent endpoint/gate partitions. For development and selection only, split the permitted 2016H1 training calendar at the fixed date 2016-04-01: January through March for upstream training, April through June for inherited endpoint/gate fitting, then evaluate July through December. For final, upstream training is 2016H1, inherited endpoint/gate fitting is 2016H2, and evaluation is 2017H1. Keep the inherited five-clock purge between stages. Report actual retained counts. If a registered split cannot support inherited fits, stop and report; do not change calendar boundaries based on performance.

Native hourly CSV values are last cumulative readings. Targets are adjacent clean-endpoint increments in kWh, available at bucket start plus one hour. Exclude publisher-interpolated, missing and negative/reset endpoints. Preserve the complete UTC hourly grid before causal input-only fill and lag construction; never fill targets. The loader reads timestamps to bound numeric target reads and refuses to parse 2017 target values unless the locked final entry point explicitly permits them.

Five auxiliary slots use the first five alphabetical non-grid cumulative channels from publisher column metadata, fixed before values: residential3 circulation_pump, dishwasher, freezer, pv, refrigerator; residential4 dishwasher, ev, freezer, heat_pump, pv. The external information budget stays 14 raw, 16 network and 19 HGB features. Each comparator sees exactly the same data. Auxiliary feature eligibility can reduce origin counts; record this separately without changing households. Fresh/delayed/unavailable/recovery are imposed experimental paths, not observed provider outage histories.

Tetouan zones 1/2/3, unchanged source and original 10-minute clocks, remain a descriptive development/selection diagnostic track. They do not influence v15 candidate selection and never enter external primary contrasts. No old final result becomes a new sample.

## Development and selection

Use all 12 registered v15 development seeds and all 12 disjoint selection seeds from `config/v15_seed_registry.json`. Use the separately registered debug seed for smoke tests. Calibration/debug seeds are not inferential samples. External development and selection use the same allowed 2016H2 target population but different computational seeds; record this reuse explicitly.

Run development to check finite behavior, constraints and fixed candidate results. Do not expand or tune the candidate grid after observing performance. Select once on the external selection rows, lexicographically by: (1) maximum excess over the original 1% domain/state harm limit versus either v11 input or raw residual, using ratios of across-seed mean losses; (2) equal-seed/equal-site mean MAE ratio versus v11 input; (3) registered candidate order. This safety-aware selection does not waive any final practical or statistical gate. If no candidate is development/selection eligible, retain the diagnostic minimum for evaluation and explicitly record ineligibility; default remains v11 unless final gates all pass.

## Files to change and immutable files

Write only this plan, `v15/market/` and `artifacts/v15/market/`. Do not edit `baseline/`, `evidence/`, any `v14/` source or result, shared docs, shared registry, or shared data contract. Hash frozen baseline and all readable prior source/evidence before and after. Root owns common integrity verification and integration.

## Contract tests before experiments

- Future-target and future-forecast poisoning cannot change an earlier issue.
- Update time is at or after complete target maturity; each origin updates once.
- Constant loss over equal physical time produces matching discount state under hourly and six-per-hour sampling.
- Long missing-clock gaps age weights and expire recent corrections without manufacturing observations.
- Zero correction, invalid expert numerical fallback, legacy floor and convex/nonnegative predictions.
- Cumulative-meter endpoint exclusion, negative resets, disconnected clock preservation, training-only scaling and final-read refusal.
- Same direct/residual design, row, weight and parameter receipts.
- Final run refuses missing/changed source, data, dependency or seed locks, and refuses reruns or reduced sample size.
- Independent paired statistics, Holm ordering and exact sign accounting.

## Final family, gates and units

Final is the 24 registered v15 computational seeds, each averaged equally across the two new sites. Native external MAE is kWh per next-hour increment. Two primary contrasts are selected policy versus v11 input and selected policy versus raw residual endpoint. Save every paired value, candidate-minus-reference difference, pointwise Student-t 95% CI, unadjusted two-sided paired t, Holm over exactly the two contrasts, exact two-sided sign tests and wins/ties/losses. Report two households separately from n=24; do not inflate n using hours or availability paths.

Promotion requires all original gates: at least 0.5% mean MAE improvement versus v11; raw residual harm no more than 0.1%; both primary Holm p values below 0.05; no registered site or site/state harm above 1% versus v11 or raw; matched information/model-budget direct HGB; valid new-domain provenance and all timing/integrity checks. Original gates are not weakened. No new static method, ablation or final-winning candidate may be substituted after lock.

## Lock, verification, fallback and artifacts

Freeze source, this plan, protocol, candidate set, selection table and selected parameter hash, seeds, shared data contract/quality record, dependency versions and input data digests. Send readiness to root and await root's execution authorization before final. Final creates an exclusive start receipt, writes case-level completion hashes, supports only integrity-checked incomplete-case resume, and refuses a completed run.

Use an independent verifier that does not import the experiment or baseline runtime to reconstruct MAE/state losses from saved forecasts, maturity checks, matched-capacity receipts, both primary paired contrasts and every promotion gate. Save raw forecasts, target/original clocks, state paths, per-origin issued experts/weights, updates, baseline receipts, runtime scopes, first120/later and transition diagnostics. Do not claim operational energy or monetary savings.

On numerical expert failure, output the exact full-legacy prediction at that issue; preserve matured-update accounting and never propagate nonfinite losses. Empty recent history means exact raw residual. On any failed promotion gate retain the v11 input research default. Report accepted, rejected and NOT VERIFIED claims in project-owned final files, with a full artifact manifest and reproduction commands. Root integrates the shared claims ledger.
