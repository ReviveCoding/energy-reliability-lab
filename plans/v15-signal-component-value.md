# SignalForge-QX-Acquire v15: component-aware acquisition value

## Problem and unchanged contract

v14 saved a small number of stable-case labels, while delay-24 improvements mixed additional fitting benefit with unnecessary certification purchases in some full-law cells. Preserve the certified prediction machinery, candidate-specific fit/audit split, allowed labels 0/32/128/512, price .1, horizon 1024 and delays 0/24/96. The original practical .01, within-delay Holm3, .02 cell-harm, weak-prior wrong-stop and stable/full-law gates are unchanged. In particular, do not weaken the original strict wrong-stop rule when its baseline rate is zero.

## New algorithm

For each complete plan at paid prefixes 0 and 32, use separate observable neighbor spaces to predict (1) certification/selection risk difference, (2) fitting risk difference, (3) waiting-loss difference and (4) label-cost difference relative to the exact v12 continuation. Certificate features predict the first component; fitted-candidate features predict the second; complete cost features predict the last two. The offline response decomposition telescopes exactly, and fixed candidates have zero same-candidate fitting gain. No latent risk, scenario, operator, seed or future prefix is an online feature.

Use 32 nearest trajectories and at least eight distinct training seeds in each head. Calibrate each support distance at the development-observation 95th percentile, excluding the entire queried seed. Two finite variants are registered: `split_mean` sums the four conditional means; `split_guard` adds 1.645 times the sum of household-independent seed-cluster standard errors of the component predictions. This is a working uncertainty heuristic, not a certificate. The zero alternative is the exact v12 continuation. Outer probe responses use inner decisions with the entire queried training seed excluded.

## Preserving v14 evidence and useful behavior

Retain the exact frozen v14 model and selected modes as a separately executed comparator and candidate fallback. It is not retrained on v15 data. Retain all v14 strong baselines and latency/selection diagnostics. In selection, choose among the two new component policies only when macro J improves over frozen v14, the combined stable/full-law objective does not worsen, and maximum cell harm versus v12 is at most .02. Otherwise use frozen v14 for that delay. This preserves the useful previous candidate without changing the deployment default, which remains v12 unless all original gates pass.

## Data and stage separation

Train on the preserved v10/v11 development trajectory bank plus 12 new v15 development seeds. No v14 final case is training data. Evaluate 12 new selection seeds to choose the per-delay variant/fallback, then freeze model, source, candidates, seeds, dependencies, statistics and chosen configuration. Use 24 sealed final seeds exactly once. Debug uses the registered separate debug bank or immutable historical development cases, never final cases. The independent unit is a seed mean over ten operator/world cells, not a trajectory, candidate or look.

Before final lock, source review identified that the inherited generator's scalar operator offset can alias the scalar gap between development and selection registry seeds. Therefore v15 adds disjoint phase namespaces of 10^12, 2*10^12 and 3*10^12 to the historical generator offset (9*10^12 for debug). The initial development/selection execution is preserved as `initial_arithmetic_rng_diagnostic` and excluded from parameter selection and inferential evidence. The finite candidate set, selection rule, registry identities and promotion gates are unchanged. All development and selection are regenerated under the phase-isolated protocol before lock; no final case was generated or inspected before this correction.

## Tests, diagnostics and artifacts

Test risk/identity poisoning, unpurchased future-prefix poisoning, exact unsupported/disabled v12 fallback, preservation of the frozen v14 comparator, monotone paid requests, immutable snapshots while waiting, additive value decomposition, zero fixed-candidate fitting and original fit/audit independence. Save raw case losses, all traces, audit allocation rows, per-seed values, component-value diagnostics and per-cell cost/risk changes. Independently recompute three primary Holm families and all original gates without importing the runtime. New code and evidence live under `v15/signal/` and `artifacts/v15/signal/`; all earlier versions remain immutable.
