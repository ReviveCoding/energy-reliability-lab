# TwinResolve-Interval v14 final handoff

## Outcome

Implementation, development, selection, the immutable protocol lock and the once-only final evaluation are complete. The independent final verifier passed on all 16 registered final seeds. The fixed candidate remains `ew_eta0p1`; latent direct remains the deployment default.

The candidate reduced controlled interval score by 0.063408% and new-period external score by 3.249922%. Both paired Holm tests pass, but controlled improvement falls short of the 0.5% practical requirement. External upper-tail penalty increased by 4.302071%, exceeding the 1% limit. The controlled simultaneous practical upper bound is 0.0151383214111, above zero; the external bound is −0.0227048687724. These failures prevent promotion. No alternative final arm was selected afterward.

| Track | EW score | Direct score | Relative change | Difference95% CI | Holm p | W/T/L |
| --- | --- | --- | --- | --- | --- | --- |
| controlled | 3.13616070808 | 3.13815054715 | -0.063408% | [-0.0032601784, -0.00071949978] | 0.0044884694 | 14/0/2 |
| external | 0.806742279181 | 0.833841476842 | -3.249922% | [-0.027292792, -0.026905603] | 2.0266171e-29 | 16/0/0 |

The primary family has two comparisons. Each seed first averages its controlled correlation/scenario cells or external site/scenario cells equally. The pointwise intervals above describe candidate-minus-direct score. Practical bounds use candidate-minus0.995 times direct and the prespecified two-test Bonferroni simultaneous 95% interval. Exact sign p values, all paired seed values and the separate eight-contrast mechanism family remain in the verification JSON/CSV.

## What was executed

There were 8 development seeds, 8 separate selection seeds and 16 final seeds. Every final seed evaluated three controlled correlations and two external household sites under independent and release-bias-shift scenarios. Controlled streams kept 600 calibration labels, 24 initialization clocks and 600 scored origins. Every external stream retained the complete 8,760-hour UTC 2018 calendar, with invalid targets skipped but clocks preserved. All 15 arms were evaluated at the same information and model budget.

The expert bank contains direct, the exact v12 common correction, lower-only and upper-only corrections. Delayed EW, fixed share and provisional-release hints are compared at the two preregistered learning rates, with unclipped-update sensitivity arms. The evaluated interval score is never clipped. The latent direct, v12 common and v12 conditional comparators use the actual frozen runtime. Final execution took598.01 seconds and was not repeated.

The actual v14 seeds and primary family are the top-level `seed_registry` and `primary_family` in the protocol lock, plus the v14 plan. Inherited v12 seed lists and explanatory selection text inside `frozen_config` were preserved as baseline metadata and are not the v14 execution instructions. See `LOCK_SCOPE.md` for the exact scope distinction.

## Components and harm gates

Scores, widths and tail penalties are native kWh on the external track and source simulation units on the controlled track. Coverage and absolute coverage error are fractions. Absolute coverage error is averaged after taking the absolute deviation from 0.8 in each cell; it is therefore different from the absolute deviation of the pooled mean coverage.

| Track | Method | Width | Lower penalty | Upper penalty | Coverage | Absolute coverage error |
| --- | --- | --- | --- | --- | --- | --- |
| controlled | ew_eta0p1 | 2.23803579 | 0.50721012 | 0.39091480 | 0.79208333 | 0.01743056 |
| controlled | latent_direct | 2.23720552 | 0.51112434 | 0.38982069 | 0.79164931 | 0.01789931 |
| controlled | v12_common | 2.24109511 | 0.49247561 | 0.39733878 | 0.79338542 | 0.01543403 |
| controlled | v12_conditional | 2.24106136 | 0.49253665 | 0.39732616 | 0.79338542 | 0.01546875 |
| external | ew_eta0p1 | 0.54935173 | 0.09677290 | 0.16061765 | 0.77306716 | 0.09122964 |
| external | latent_direct | 0.55903285 | 0.12081585 | 0.15399277 | 0.75825022 | 0.11955924 |
| external | v12_common | 0.53884942 | 0.07977399 | 0.16980994 | 0.81279789 | 0.03222580 |
| external | v12_conditional | 0.53878538 | 0.07962125 | 0.16983030 | 0.81291828 | 0.03200058 |

| Track | Phase | Metric | Relative change | Gate |
| --- | --- | --- | --- | --- |
| controlled | all | lower_tail_penalty | -0.765806% | PASS |
| controlled | all | upper_tail_penalty | +0.280671% | PASS |
| controlled | first 120 | mean_interval_score | +0.000000% | PASS |
| controlled | later | mean_interval_score | -0.078794% | PASS |
| external | all | lower_tail_penalty | -19.900494% | PASS |
| external | all | upper_tail_penalty | +4.302071% | FAIL |
| external | first 120 | mean_interval_score | +0.000000% | PASS |
| external | later | mean_interval_score | -3.403366% | PASS |

The first 120-hour expert intervals remain direct under the inherited correction warmup. The later-phase mean-score gates pass. All required phase cells contain observed targets in this final evaluation. The verifier would explicitly fail and mark missing evidence NOT VERIFIED rather than silently drop a missing household or phase.

| Declared gate | Outcome |
| --- | --- |
| baseline_preserved | PASS |
| both_tracks_mean_improvement_at_least_0_5_percent | FAIL |
| both_tracks_primary_holm_below_0_05 | PASS |
| both_tracks_simultaneous_practical_bound_below_zero | FAIL |
| direct_fallback_available | PASS |
| every_required_phase_and_tail_cell_observed | PASS |
| first 120_later_harm_within_1_percent | PASS |
| lower_upper_tail_harm_within_1_percent | FAIL |
| timing_poisoning_original_score_and_convex_support | PASS |

## Preserved mechanism comparisons

| Track | Candidate | Reference | Relative score change | Holm p |
| --- | --- | --- | --- | --- |
| controlled | fixed_share_eta0p1 | ew_eta0p1 | +0.009819% | 0.03108454 |
| controlled | optimistic_eta0p1 | fixed_share_eta0p1 | +0.012229% | 0.0069399401 |
| controlled | fixed_share_eta0p1_unclipped | fixed_share_eta0p1 | -0.005899% | 0.030171631 |
| controlled | v12_common | latent_direct | -0.230742% | 0.030171631 |
| external | fixed_share_eta0p1 | ew_eta0p1 | +0.855100% | 1.1095622e-26 |
| external | optimistic_eta0p1 | fixed_share_eta0p1 | -0.225119% | 2.5326324e-23 |
| external | fixed_share_eta0p1_unclipped | fixed_share_eta0p1 | +0.027955% | 1.562172e-11 |
| external | v12_common | latent_direct | -5.445654% | 9.8145784e-29 |

These are the prespecified secondary comparisons at the already selected learning rate. They do not authorize a post-final change of the primary candidate. The common correction can achieve a lower aggregate score while carrying a larger upper-tail penalty, as the component table shows. Mean-score improvement alone is not the promotion rule.

The direct-weight recovery diagnostic uses a return to at least 0.7 direct weight for 24 consecutive clocks after the midpoint. In release-bias-shift streams, all 48 controlled streams satisfy this immediately; all 32 external streams are right-censored. The minimum direct contribution remains at least 0.5 at every issue. This is a weight-path diagnostic, not a performance-recovery, risk or safety guarantee. Full paths and censored indicators are preserved.

## Independent validation and optimizer limitations

All 11 core contract tests and 3 synthetic missing-evidence tests pass. The independent verifier reconstructs all 2,400 final metric rows from 160 complete stream archives and checks2,570,496 recorded final updates. Every update belongs to the originally issued expert interval and occurs at its issue plus 24 clocks. Provisional hints enter only after their 2/8-hour release, replace earlier stages and expire at final maturity. Every interval remains ordered; physical external support and the direct floor are verified.

The frozen offset solver reports 109 non-success statuses among 48,960 final fits. All are v12 common fits on residential5 with status 2 and zero completed iterations. Every such event retained exactly the previously issued coefficient vector; none selected the zero coefficient fallback. All stored objectives are finite and better than the zero candidate, with maximum objective-minus-zero−0.00122807109006. The inherited rule chooses the best finite option among zero, previous coefficients and the optimizer result. All 80 chosen latent fits and all their starts report success.

The 109 offset fits are not described as converged. Their exact performance impact relative to a hypothetical successful optimization is unknown. No optimizer setting was changed, no seed was rerun and no case was removed. The stored intervals, actual scores and safeguards were independently verified. `FINAL_OPTIMIZER_DIAGNOSTIC.json` and `FINAL_OPTIMIZER_FAILURE_ROWS.csv` expose every affected event.

The pre-final missing-cell verifier amendment followed independent read-only review and changed only reporting/test code. Every original development contrast field remained exactly unchanged. Its original source commit, prior report and amendment receipt remain preserved. Locked runtime, protocol, selected parameters and historical source remain unchanged after the final lock; the baseline verifier confirms all 762 historical files and five entrypoints.

## External provenance and independent target reconstruction

The external targets are original OPSD household_data 2020-04-15 cumulative grid-import readings, converted to hourly kWh increments under the recorded CC-BY-4.0 metadata. Any missing or publisher-imputed current/prior endpoint, or negative/reset increment, invalidates the target. Native meter availability is bucket start plus one hour. The 2/8/24-hour provisional/final histories are simulated for this experiment and do not constitute a real publication archive.

| Site | Calendar hours | Observed targets | Missing targets | Maximum native reconstruction error |
| --- | --- | --- | --- | --- |
| DE_KN_residential5 | 8760 | 5962 | 2798 | 1.11e-16 kWh |
| DE_KN_residential6 | 8760 | 2351 | 6409 | 4.441e-16 kWh |

A separate script imports no experimental module. It re-read the original cumulative endpoints, recomputed increments and all masks, and compared them with native values recovered from prepared final arrays as `y*scale+centers`. Both 8,784-clock axes including 24 warmup hours match exactly, as do validity masks and native plus-one-hour availability. The small differences in the table are residual-normalization roundoff. The audit also confirms that the protocol lock preceded final access. Its JSON, source script and command log are retained.

HGB training is fixed to 2016 before the final 624 hours, with the original v10 model and lag 24-or-older features. Final preparation reuses the exact locked model. Calibration uses only the preceding 600 matured residual observations. Residential5 and residential6 are shared with the Market project. There are two external households, not 16 households; seeds randomize simulated releases conditional on the fixed target sequences and models. Cross-project reuse cannot be counted as additional population evidence.

No general population improvement, real publication-revision validation, conformal coverage, regret, production savings or hardware safety is established. Exact v13 replay remains unavailable because its original source archive was not supplied.

## Deliverables and preservation

Branch: `v14/twin`.
Worktree: `/workspace/scratch/ff558324e430/energy_work/worktree-twin`.
Implementation commits: `112d0c8` and verifier-only `c5b1d56`.
Readiness commit: `b143e81`.
Artifact root: `artifacts/v14/twin/`.

The current full manifest inventories 643 files totaling 746,107,538 bytes, excluding the manifest's own bytes. It covers every development, selection and final artifact, all issued bounds and weight paths, per-seed/phase rows, preparation/model records, optimizer diagnostics, source provenance, the independent target audit, final verification and command receipts.

Current `ARTIFACT_MANIFEST.json` SHA256: `26227b412f5ac908a3a225668c8a5a4e4a78fceef5f07fa998039b2a2097ce0d`.
Exact preserved `READINESS_ARTIFACT_MANIFEST.json` SHA256: `9e94b11054b5d6a42e59074da01291ae444ff5e84aaa4b1b1564361dea10c6cb`.
Protocol lock SHA256: `b80d58a71808bfda86114ae39b0c369cb7e87d661ff5e6268c14e572667ef218`.
Final verification SHA256: `e648939e27ecdf87e9b50f89828ddf7c4b739d6f6d6590d86bc11871b08281ac`.

The earlier readiness handoff is a dated pre-final snapshot; its original manifest bytes now remain at the readiness-manifest path above. Nothing in that snapshot is used to overwrite final findings. The shared sealed raw CSV remains outside this worktree under `../external_opsd/`; integrated delivery must preserve that source once alongside the project packages.

## Rechecking completed evidence

```bash
python3 -B start.py --check
python3 -B v14/twin/test_contracts.py
python3 -B v14/twin/test_verifier.py
python3 -B v14/twin/verify.py final
```

The scientific final command has already run once and must not be run again in this artifact root. A deliberate reproduction needs a separate clean output copy and is an implementation replay, not a new statistical sample. Final policy and thresholds are frozen regardless of the result.
