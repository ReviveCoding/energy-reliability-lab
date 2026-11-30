# DeviceGuard-Sense v14: monitor-to-policy value

## Problem and estimand

Estimate the change in five-condition, heterogeneous-response macro J against the exact bundled v12 anchor-monitor-horizon policy. J remains standardized MSE plus 0.02 times every new audit/deployment/monitor purchase cost divided by 36,864 deployment cases. The budget is 0.5 cost units per case. Lower is better. Conditions are AR1, seasonal, regime shift, post-sentinel shift, and after-current-audit shift. The independent unit is one registered seed, after averaging conditions. Homogeneous and literal-null responses are diagnostic strata, not additional independent replicates.

## Locked baseline and immutable inputs

Use `baseline/v12/deviceguard/methods.py` and its exact imported v11/v10/v8/v6/v5 implementations. Keep the original 384 fitting households, 32 fixed-audit households, 128 test households, four windows, 24 cases, source-model screen, updater, query deadline, and target-plus-two maturity. Do not modify `baseline/`, `evidence/`, or shared contracts. Save and verify their hashes. The v13 original overlay is unavailable. An independently defined boundary-monitor diagnostic has its own name; it is not an exact v13 replay.

## Proposed algorithm

Maintain a Gaussian state-specific posterior for the ratio of exact paired acquisition gain to source-model base score. Initialize it from household-aggregated, paid audit gains; advance posterior variance with a fixed random-walk variance rate, and assimilate only strictly matured paid monitor gains. The posterior is a working model, not a safety certificate.

For a proposed state monitor batch, compute the standard deviation of the possible posterior-mean change. Separately save (1) the probability of crossing the gain-versus-price gate, (2) expected remaining-horizon gain conditional on a crossing, and (3) expected value minus the conservative query-plus-label cost. The remaining horizon uses stipulated batch metadata only. No target, unpurchased reading, or scenario label is available to the decision rule. The normal expected-improvement identity supplies the one-batch value calculation.

Compare MPV point, MPV lower-bound, and MPV-safe policies. Point and lower-bound use posterior gain gates. MPV-safe changes the v12 action only when a state has at least 16 matured monitor rows from at least eight distinct households and a one-sided 95% posterior bound supports the change. Otherwise it uses the same v12 conditional gate and planned monitor request. Frozen v10 state restrictions cannot reopen. A supported negative state can suspend acquisition; valuable monitoring of a suspended state can revalidate it. Safe support disabled must exactly reproduce v12 choices and costs.

## Candidate set and selection

Only random-walk variance rates 0 and 0.01 times the initial observation variance are considered. All other constants are fixed before execution: source-ratio prior mean 1, prior variance 1, posterior bound 1.645, 16 rows/eight households support, and original per-tick monitor batch limits. Development uses all eight registered development seeds. Select the rate by lowest five-condition heterogeneous macro J for MPV-safe, breaking ties toward zero; record every harm gate, without declaring development promotion. Run all eight selection seeds with that one chosen rate. Selection checks do not trigger retuning. Lock the selected configuration and source before any final execution.

## Baselines and diagnostic arms

Evaluate no-query, sensitivity-optional, v12 anchor-static, exact v12 anchor-monitor-horizon, the independently reconstructed boundary diagnostic, MPV point, MPV lower, MPV-safe, and an evaluation-only full-information oracle. The oracle can inspect future outcomes and readings solely to provide a diagnostic ceiling and is never a selectable policy. All scientific comparisons retain real cost and budget accounting. The oracle is not evidence for deployability.

## Information, leakage, and cost tests

Use the inherited MaturedMonitor boundary: requested sensor readings enter only after the request is frozen, and a target enters only when label-arrival clock is strictly less than the current clock. Test future-value poisoning, unpurchased-value poisoning, equality at maturity, rejected-state gates, exact unsupported-v12 equivalence, query overlaps, unique-label deduplication, budget caps, posterior finiteness, and the gate-flip/value identity. Deployment plus extra monitor queries plus distinct monitor labels plus upfront audit must reconcile exactly. Record all query/target/label/use timestamps and monitor utilization. The inherited objective excludes launch opportunity cost; record launch waiting time and requested-label delay separately without inventing a new monetary term.

## Final comparison families and gates

After independent readiness review, run all 16 registered final seeds once. A run-start receipt is created exclusively; existing final outputs cannot be silently replaced. The primary family contains MPV-safe versus v12, sensitivity, and no-query macro J (three tests). The state-harm family contains AR1/seasonal versus v12 and sensitivity, plus the three shift conditions versus no-query (seven tests). Mechanism contrasts point versus v12, lower versus point, safe versus lower, and boundary reconstruction versus v12 are a separate four-test diagnostic family. Save two-sided paired t tests, exact two-sided sign tests, pointwise 95% CIs, within-family Holm values, and wins/ties/losses. All row/case/fold counts are descriptive only.

Promotion requires at least 0.5% mean primary J reduction, primary Holm p below 0.05, AR1 and seasonal harm no more than 1% against both v12 and sensitivity, all three shift harms no more than 0.5% against no-query, and every information/cost/timing validity test. Retain v12 if any gate fails. Exact v13 reconstruction equivalence remains NOT VERIFIED and cannot be claimed from this experiment.

## Files and artifacts

New source and tests live only in `v14/device/`; this plan lives in `plans/`. Results live in `artifacts/v14/device/` with per-seed checkpoints, query and decision diagnostics, independent comparisons, selected parameters, environment/source/seed locks, start/completion receipts, and a manifest. Final seeds remain sealed until root review. A standalone verifier must recompute primary contrasts without importing the experiment runtime.

## Fallback and reporting

Keep v12 as the research default unless all promotion gates pass. Report synthetic provenance, household clustering in decision heuristics, unavailable exact v13 replay, the lack of a formal risk guarantee, and the inherited deferrable-batch waiting-cost scope. No production savings, household privacy, operational forecasting, or general safety claim follows.
