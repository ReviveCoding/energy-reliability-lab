# DeviceGuard-Sense v15 final handoff

## Outcome and revision

Retain v12 anchor-monitor-horizon. The selected `fresh_recent` policy improves
the final heterogeneous five-condition mean J by 0.0835624245% versus v12,
with primary-family Holm p=0.005752906683861808. That improvement is below the
unchanged 0.5% practical requirement. After-current-audit shift harm versus
no-query is 11.1055401579%, above the unchanged 0.5% limit. Both failures are
preserved, and the policy is not promoted.

Branch: `v15/device`. Scientific source commit:
`fc901317f0b3a6b3eca00d8e6af9ea33a8c81258`. Worktree:
`/workspace/scratch/ff558324e430/energy_work/worktree-v15-device`.
Finalization added only documentation and derived evidence. It did not change
scientific Python files, locked settings, selected parameters or existing raw
artifacts, and did not rerun experiments or the verifier.

## Implemented method

The new rule retains the exact v12 paid monitor schedule, source eligibility
anchor, gain learner, reserved budget and acquisition fallback. It adds a veto
based only on fresh purchased paired gains whose labels matured strictly before
the current decision. The new bound excludes the initial audit, groups rows by
household within an observable state, and subtracts the acquisition price from
each gain. The runtime does not receive the simulator condition name.

`fresh_recent` uses the most recent eight decision-clock units, at least four
distinct households and the working upper bound mean + 1.645 times household
standard error. If this upper bound is negative, it suspends acquisitions that
the current v12 boundary would otherwise permit. Insufficient support gives the
exact v12 action. Further paid monitor evidence can remove the veto, but a
closed initial eligibility anchor cannot reopen. The bound is a working
decision heuristic, not an anytime confidence sequence or safety theorem.

The only other selectable candidate, `fresh_cumulative`, uses all mature rows
and at least eight households. Development selected recent evidence by the
registered macro-J rule among stable-harm-eligible candidates. The independent
selection stage validated that choice and did not refit or retune it. The fixed
0.01 process-rate setting belongs to the retained MPV diagnostics; the fresh
veto itself uses the declared household/window rule.

## Seeds, estimand and primary results

There was one debug smoke seed, 12 development seeds, 12 selection seeds and
24 new final seeds. The final execution occurred once after source lock and
root readiness review. Each final seed includes five conditions, three response
types and 11 methods, producing 3,960 metric rows. Those rows are dependent
within each seed and do not increase the primary sample size beyond 24.

The primary estimand uses the heterogeneous response, budget 0.5 per decision
case and price 0.02. J equals saved deployment MSE plus price times actual total
paid cost divided by decision cases. Five conditions receive equal weight
within each seed. Initial launch opportunity cost is excluded by the inherited
deferrable-batch objective; waiting clocks are reported separately.

| Primary reference | Selected mean J | Reference mean J | Relative change | Paired difference 95% CI | Holm t p | Wins / ties / losses |
|---|---:|---:|---:|---|---:|---|
| v12 anchor-monitor-horizon | 0.5406553584344725 | 0.5411075209981431 | -0.0835624245% | [-0.0007593785632807446, -0.00014494656406019153] | 0.005752906683861808 | 14 / 4 / 6 |
| Sensitivity optional | 0.5406553584344725 | 0.5584573786533680 | -3.1877133152% | [-0.018644739728640208, -0.016959300709150550] | 3.67302083341883e-23 | 24 / 0 / 0 |
| No query | 0.5406553584344725 | 0.5510249002273762 | -1.8818644654% | [-0.011788611098871271, -0.008950472486935890] | 3.891638121051495e-13 | 24 / 0 / 0 |

The exact sign p-value versus v12 is 0.11531829833984375. The other two primary
sign p-values are 1.1920928955078125e-7. The original promotion rule uses the
Holm-adjusted paired t result. The difference between t and sign results is
retained in the evidence and does not change that rule.

| Phase | Seeds | Selected J | v12 J | Change versus v12 | Primary Holm p |
|---|---:|---:|---:|---:|---:|
| Development | 12 | 0.5446235044494131 | 0.5452173545149258 | -0.1089198758% | 0.039785389290868334 |
| Selection | 12 | 0.5455089780101349 | 0.5460936513429704 | -0.1070646640% | 0.045510190474159460 |
| Final | 24 | 0.5406553584344725 | 0.5411075209981431 | -0.0835624245% | 0.005752906683861808 |

These stages are not pooled as a single independent confirmation sample.

## All promotion gates

| Gate | Observed result | Decision |
|---|---|---|
| At least 0.5% mean J improvement over v12 | 0.0835624245% | Fail |
| Primary Holm-adjusted paired t p below .05 | 0.005752906683861808 | Pass |
| AR1 and seasonal harm versus v12 and sensitivity at most 1% | Worst +0.8022044327%, seasonal versus sensitivity | Pass |
| Three shifted-condition harms versus no-query at most 0.5% | After-current-audit +11.1055401579% | Fail |
| Strict timing and no future/unpurchased leakage | Thirteen contracts and saved receipt checks passed | Pass |
| Complete actual-cost reconciliation and original cap | Reconciled for all 3,960 rows | Pass |
| Baseline preservation | All 762 frozen baseline digests match | Pass |
| Monitor use and waiting scope reported | Counts and clocks below; launch opportunity cost excluded from J | Reported |

Passing the 1% stable-harm gate does not mean zero stable-condition harm. The
selected rule is worse than v12 in AR1 and seasonal means, and worse than
sensitivity in both. The maximum permitted harm is a practical threshold.

## Condition and method comparisons

The following means use the same heterogeneous final seed records. Condition
comparisons to v12 beyond the registered state-harm contrasts are descriptive
diagnostics, not new promotion tests or causal claims.

| Condition | Selected J | v12 J | No-query J | Change versus v12 | Change versus no-query |
|---|---:|---:|---:|---:|---:|
| AR1 | 0.481106767540 | 0.480750691447 | 0.521415931915 | +0.0740666835% | -7.7307120684% |
| Seasonal | 0.354457396825 | 0.353538844018 | 0.435349270054 | +0.2598166574% | -18.5809139449% |
| Regime shift | 0.561088066802 | 0.561088066802 | 0.561088066802 | 0% | 0% |
| Post-sentinel shift | 0.616889266287 | 0.616889266287 | 0.616478341446 | 0% | +0.0666568172% |
| After-current-audit shift | 0.689735294718 | 0.693270736437 | 0.620792890920 | -0.5099655203% | +11.1055401579% |

The macro gain versus v12 comes from the after-current-audit condition, partly
offset by AR1 and seasonal losses. The other two condition means are identical
to v12. In post-sentinel shift, no deployment or monitor purchase is made and
the remaining excess J is the paid initial audit. In after-current-audit shift,
the selected MSE is 0.6826205169768836 versus no-query 0.6207928909199705, with
an additional price component of 0.0071147777416086. The veto reduces the v12
loss but leaves substantial prediction harm. This decomposition is descriptive.

| Retained method | Final heterogeneous macro J |
|---|---:|
| Fresh recent, selected | 0.5406553584344725 |
| Fresh cumulative | 0.5408078744233058 |
| v14 MPV point | 0.5407177083696133 |
| v14 MPV lower | 0.5465608896006263 |
| v14 MPV safe | 0.5410430286481204 |
| v12 anchor-monitor-horizon | 0.5411075209981431 |
| Static anchor | 0.5419468534173827 |
| Boundary diagnostic reimplementation | 0.5418933122404886 |
| Sensitivity optional | 0.5584573786533680 |
| No query | 0.5510249002273762 |
| Evaluation-only future-information oracle | 0.4770243492201431 |

The oracle receives free future information and is not a deployable comparator.
The boundary reimplementation is not an exact v13 replay; original v13 source
is still unavailable. The two-test mechanism family reports recent versus v14
safe change -0.0716523813% with Holm p=0.02917594414986497, and recent versus
cumulative change -0.0282015104% with Holm p=0.05937653773057586. Neither can
replace a failed primary promotion gate. The full report retains the separate
three-test primary, seven-test state-harm and two-test mechanism families.

## Paid monitoring, cost and time

Across the selected policy's 120 heterogeneous seed-condition records, there
are 8,520 paid monitor requests, 8,493 distinct paid labels and 8,520 used
monitor rows. Shared labels are charged once. There are zero pending rows and
zero requests that mature after their last eligible decision. By-end monitor
row utilization is 100%; this is an observed utilization count, not a guarantee
that the evidence arrives soon enough to prevent all harmful actions.

There are 7,397 monitor queries overlapping deployment purchases, 1,123 extra
monitor-query cost units and 16,986 monitor-label cost units. Fresh evidence is
supported at 910 of 2,190 eligible observable-state decision points, or
41.5525114%. The trace records 26,867 within-decision suspensions/action changes
relative to the v12 boundary evaluated at those same decisions. That count is
not an independent sample size or a claim of net savings versus a full alternate
policy run. Forbidden-anchor and late purchases are both zero.

Monitor delay is eight clock units. The selected deployment launch clock is 44
in the audit-screened conditions and zero in regime shift. These waiting clocks
are retained but their initial opportunity cost is excluded from inherited J.
No operational energy or financial savings are inferred from this simulator.

## Verification, preservation and artifacts

Root completed final execution and the independent verifier before this
finalization task. Final elapsed time is 559.8831359070027 seconds. The verifier
reconstructed all 12 comparisons from saved seed rows, reconciled J and actual
cost components, checked 89,560 monitor receipt rows, and checked every saved
checkpoint digest. Its statistics process does not import the experiment
runtime; it separately runs the contract tests and baseline preflight.

Finalization independently rehashed all eight locked scientific files, all
246 root-locked pre-final files, all 762 baseline files and 392 checkpoint raw
files across the four stages. All 1,121 prior snapshot files present in this
worktree match, including 359 v14 files. The 1,736 older snapshot files not
materialized in this worktree are not claimed to have been reverified here.
Every existing project file was hashed before finalization and remains unchanged.

The protocol lock SHA256 is
`7f292551e0c0808d21c8d78ab8981b1c16118260731301b4242914e6417b1e26`.
`FINALIZATION_INTEGRITY.json` records these checks.

The full `ARTIFACT_MANIFEST.json` under `artifacts/v15/device/` covers every
project artifact except itself, all own source/docs, and locked dependencies.
`FINAL_SUMMARY.json` retains all primary/state/mechanism comparisons and exact
per-seed values. The new method/condition, method/macro and paid-monitoring CSVs
provide descriptive views without replacing any original report. Final,
development and selection execution logs have been copied byte-for-byte into
the artifact directory. Git contains compact evidence; the raw gzip checkpoints
must also accompany the complete artifact delivery.

The measured environment is Linux, Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0,
pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0, with
numerical thread settings fixed to one. No native Windows scientific run is
claimed here. The data are simulated; seeds are not independent observed
households, hardware devices or deployment sites. Complete household privacy,
uniform safety and production deployment are not established.

## Reproduction

Do not repeat the completed scientific final. To reproduce the saved-data
statistics, make a separate copy with all raw artifacts and run:

```bash
python3 -B v15/device/verify.py final
```

That command writes derived comparisons, its verification report and test log,
so it must not be run in the immutable delivered copy. A new scientific
replication requires a new registered protocol and new final seeds. The original
one-time final command is retained in `final/RUN_START.json` for provenance.
