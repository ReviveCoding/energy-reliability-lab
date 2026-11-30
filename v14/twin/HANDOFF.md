# TwinResolve-Interval v14 readiness handoff

## State and source

Branch: `v14/twin`.
Worktree: `/workspace/scratch/ff558324e430/energy_work/worktree-twin`.
Scientific implementation commit: `112d0c8`.
Verifier-only robustness commit: `c5b1d56`.
Final status: not started. The 2018 target values and all 16 final seeds remain unopened at this lock. Root performs the final readiness review and baseline hash check before the once-only command.

The new files are `methods.py`, `external.py`, `external_contract.json`, `run.py`, `verify.py`, `test_contracts.py`, `test_verifier.py`, this handoff, README and claims. The preregistration is `plans/v14-twin-delayed-aggregation.md`. All 762 historical files and five entrypoints pass the supplied baseline verifier. No files under baseline/ or evidence/ changed.

## Actual evaluation and decision

All eight registered development seeds and all eight distinct selection seeds completed. Each seed evaluates three controlled correlations and two external sites, each under two release scenarios. Every controlled case has 600 scored origins; every external case retains all 8,760 calendar hours of 2017. All 15 arms, including direct and both frozen v12 common/conditional comparators, use the same predictor and information budget. No toy substitute or reduced annual horizon was used.

| Stage | Track | EW score | Direct score | Relative change | Holm p | W/T/L |
|---|---|---:|---:|---:|---:|---:|
| Development | controlled | 3.12502767112 | 3.12642462485 | -0.044682% | 0.164108 | 6/0/2 |
| Development | external | 0.727263322898 | 0.78226066361 | -7.030565% | 1.56927e-17 | 8/0/0 |
| Selection | controlled | 3.11329604839 | 3.11453269508 | -0.039706% | 0.00417863 | 7/0/1 |
| Selection | external | 0.727607491154 | 0.782431389673 | -7.006863% | 1.05104e-16 | 8/0/0 |

The fixed diagnostic candidate is `ew_eta0p1`. None of the six selectable development candidates passed every development eligibility condition. Selection reproduced a substantial conditional external score decrease but an external upper-tail penalty increase of 2.91617%, exceeding the 1% limit. Controlled score improvement is below the 0.5% practical criterion. Direct therefore remains the default. The final evaluation must retain this chosen candidate and all preregistered ablations regardless of its outcome.

## Validity and review

Eleven core contract tests and three synthetic verifier tests pass. Exact frozen-reference equivalence is tested on the actual 624-origin controlled stream; the external smoke independently matches direct exactly and v12 common/conditional within 5.55e-17 native kWh. Per stage, the independent verifier reconstructs 1,200 original-score rows from 80 complete stream archives and checks 2,457,600 recorded final updates. Development had 24,480 frozen offset fits and no reported optimizer failures. Independent statistical code imports no runtime modules.

Read-only review identified a missing-evidence reporting edge case before final access. A narrow verifier-only amendment now checks every expected seed/site/scenario phase cell, emits null plus NOT VERIFIED for unavailable evidence, and fails the relevant gate without silently dropping a household or reducing Holm multiplicity. Three synthetic tests cover it. Both actual stages were reverified from unchanged archives; every prior development comparison field is exactly unchanged. The original verifier report and source commit are preserved in `PRE_FINAL_VERIFICATION_AMENDMENT.json` and its referenced artifacts. Runtime, model, candidate, threshold, seed and target code did not change.

The isolated initial ad hoc external-reference audit imported the inherited `run` name because baseline imports modify sys.path. It stopped before evaluation. The correction read the frozen protocol directly; its failure receipt and successful numeric equivalence record are preserved. No experiment data or algorithm was rerun or altered because of that audit.

## Provenance and limitations

Real targets are OPSD household_data 2020-04-15 hourly cumulative grid-import increments in kWh under the recorded CC-BY-4.0 metadata. Missing or publisher-imputed current/prior endpoints and negative/reset increments are invalid targets. Target clocks remain contiguous. Native meter availability is bucket start plus one hour; the study deliberately simulates provisional/final releases at 2, 8 and 24 hours. Every target-derived predictor feature uses an origin at least 24 hours old. HGB training is fixed to 2016 before its final 624 hours. Final preparation reuses the exact locked model rather than fitting again.

Residential5 and residential6 are the same two eligibility-selected domains used by Market. External statistical uncertainty conditions on these fixed targets and predictors while the registered seeds randomize simulated release noise. Neither 16 seeds nor the second project counts as new household populations. There is no real release archive, no deployment or coverage claim, and no exact v13 source replay.

## Locked artifacts

The pre-final manifest inventories 343 files, totaling 467,752,534 bytes. It includes preparation/model records, per-seed tables, issued bounds, all expert weight paths, update ledgers, diagnostics, selected parameters, command receipts, comparisons, verification reports and read-only external provenance snapshots.

Artifact root: `artifacts/v14/twin/`.
Manifest: `ARTIFACT_MANIFEST.json`, SHA256 `9e94b11054b5d6a42e59074da01291ae444ff5e84aaa4b1b1564361dea10c6cb`.
Protocol lock: `protocol_lock.json`, SHA256 `b80d58a71808bfda86114ae39b0c369cb7e87d661ff5e6268c14e572667ef218`.
Readable native metrics: `READINESS_METRICS.csv`.

The shared sealed raw CSV is outside this worktree at `../external_opsd/household_data_60min_singleindex.csv` and must be preserved once with the integrated delivery. Source, seed, protocol, exact dependencies, prepared development files, selected parameters and raw source hash are all recorded by the final lock. Final outputs are deliberately absent from this readiness manifest.

## Exact commands

```bash
python3 -B start.py --check
python3 -B v14/twin/test_contracts.py
python3 -B v14/twin/test_verifier.py
python3 -B v14/twin/verify.py development
python3 -B v14/twin/verify.py selection
```

Completed-stage runs reject repetition. After root readiness review, execute the final once:

```bash
python3 -B start.py --check
python3 -B v14/twin/run.py final --confirm-locked-final
python3 -B v14/twin/verify.py final
```

The final command creates its exclusive start receipt before loading held-out target values. It checks the source/environment/selection/prepared hashes. A resume is allowed only for complete matching checkpoints and cannot overwrite or rerun a completed seed; incomplete seeds require preserved failure review. No extra approval from the user is needed because the implementation and evaluation are already authorized.
