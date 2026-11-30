# DeviceGuard-Sense v15: fresh paid evidence veto

## Problem and fixed estimand

The v14 analysis found stale positive audit evidence after the current audit, with most harm attributable to prediction error. The original v12 monitor mixes the initial audit with a small number of fresh rows; v14 safe posterior rarely changes an action. The v15 estimand remains the heterogeneous five-condition mean J at budget .5 and price .02. No simulator condition is available to the policy.

## Algorithm and finite candidate set

Keep the exact v12 horizon monitor schedule, paid gain learner, anchor eligibility, cost reserve and fallback. In addition, compute fresh paired net gain from strictly matured monitor rows, grouped by household within each observable state. Do not mix the initial audit into this fresh evidence. Suspend v12 deployment acquisitions in a state when the upper working bound on its fresh mean net gain is negative. The bound is a decision heuristic, not a formal sequential safety certificate. Reconsider suspension after each new mature batch; closed initial audit states remain closed.

Two registered variants use the same upper multiplier 1.645: `fresh_recent` uses the last 8 decision-clock units and at least 4 distinct households; `fresh_cumulative` uses all mature rows and at least 8 distinct households. Insufficient support gives the exact v12 action. A fixed diagnostic disabled variant tests exact fallback equivalence. All requested monitors retain the original horizon rule, even while acquisition is suspended, so reconsideration uses paid information and can resume only the original v12 eligible action.

## Baselines and information

Retain no-query, sensitivity, static anchor, v12 horizon, the frozen v14 point/lower/safe and boundary diagnostic, and the labeled future-information oracle. `fresh_selected` is chosen before final and compared with v12, sensitivity and no-query in the original three-test primary Holm family. Add a descriptive historical contrast versus frozen v14 safe, outside the primary family. Only observable metadata, original audit and purchased, matured paired outcomes enter decisions; future and unpurchased payloads must not.

## Development and selection

Use the registered v15 debug bank for contract/smoke runs, 12 development and 12 selection seeds, then 24 sealed final seeds. Select the minimum development heterogeneous macro J among variants whose development stable-cell harm versus both v12 and sensitivity is at most 1%; if none qualifies, select the smallest observed maximum stable harm and report ineligibility. Selection is a fixed validation stage and does not change parameters. Keep practical promotion gates identical to `docs/EXPERIMENT_CONTRACT.md`: .5% macro improvement, Holm p<.05, stable harm<=1%, shifted-cell harm versus no-query<=.5%, no leakage and full cost reconciliation.

## Tests and diagnostics

Before full experiments test exact unsupported fallback, strict maturity, future/unpurchased poisoning, no closed-anchor reopening, duplicate labels/query-overlap cost, positive/negative fresh evidence, time-window expiration and stable household clustering. Save state support and upper-bound traces, suspended purchases, first suspension time, mature row age, monitor utilization, deployment losses and all receipts. Report delay-imposed limits on detecting a shift; no oracle or post-final tuning is allowed.

## Lock, evidence and files

New source: `v15/device/`. New artifacts: `artifacts/v15/device/`. Hash all source, inherited baseline dependencies, plan, seeds, selected parameters, environment and statistics before final. Execute final once and independently recompute primary contrasts from per-seed rows without runtime imports. Preserve all prior source/evidence; default remains v12 unless every unchanged gate passes. Deliver full source, rows, receipts, lock, manifests, claims and reproducible commands.
