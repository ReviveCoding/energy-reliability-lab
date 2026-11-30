# PhysicalTwin-Audit v14 change plan

Date: 2026-11-30. This plan precedes implementation and all v14 outcome inspection.

## Problem and locked baseline

The v13 cellwise hard selector was unstable. Retain the executable v12 fixed Gray7 singleton, the original four-candidate audit, unchecked target fits, legacy pooled fit, and frozen physics. The baseline import is `baseline/v12/physical/core.py`; no historical file may change. Exact v13 cellwise replay remains pending its original source archive.

## Proposed algorithm

Fit the existing constrained Gray4 and Gray7 learners on the same target measurements as the v12 baseline. Estimate a convex Gray7 weight from development-only, independently generated validation responses. Partially pool each mechanism/shift development stratum toward the mean of its mechanism, shift, and global pooled weights, using a fixed local-to-pooled ratio of 1:1. Use eight leave-one-development-seed fits to measure weight stability. A safe path uses Gray7 for strata with a leave-one-seed weight range above 0.25 or fewer than six supporting development seeds.

Hidden simulator labels are forbidden at deployment. Development stratum labels may train the hierarchy, but runtime routing uses only pre-audit observed mean temperature and the fitted Gray7 discharge and order coefficients. Soft nearest-centroid routing uses standardized development features, bandwidth 1, and a fixed support radius of 3. Unsupported observations fall back to Gray7. The observed-feature hard selector is an independently implemented diagnostic, not a reproduction of v13.

## Information available at decision time

The runtime receives target inputs, purchased target fitting responses, the fitted Gray4/Gray7 models, and a frozen weight registry. It does not receive true mechanism strength, degradation identifiers, noise-mode identifiers, validation/test responses, or audit outcomes. Audit responses may choose only deployment strength lambda after the path is fixed. Original four-candidate counts are retained even after reduction to one candidate.

## Files to change and preserve

New code/tests/protocol and project claims live under `v14/physical/`; results under `artifacts/v14/physical/`. Preserve `baseline/`, `evidence/`, all existing locks and the registered seed registry byte-for-byte. This branch does not modify the shared claims ledger.

## Experiments and selection rule

Use exactly the registered eight development seeds and eight selection seeds. Retain three mechanisms, four operating cells, all five original audit-noise modes, 1024 continuous-domain test pairs, and the original sigma, physical box, alpha and menu margin. Development validation outcomes train weights, and every fitted path is frozen before independent audit observations. Selection seeds provide an untouched development-validation readout; they do not update cell weights, routing centroids, fallback thresholds, or candidate definitions. The primary candidate is the safe hierarchical path, chosen a priori.

Compare frozen physics, legacy pooled four-candidate, target four-candidate, v12 fixed Gray7 singleton, independent observed-feature hard cell selector, stability selector, hierarchical path, safe hierarchical path, and unchecked target Gray7 fits. Store v13 source unavailability explicitly rather than relabeling a reconstruction.

## Audit and cost contracts

IID uses 108 fitting pairs and 36 audit pairs; correlated Gaussian uses 72 fitting and 72 audit pairs. Each audited method costs exactly 144 pairs, with the legacy source72+target36+audit36 separately identified. Audit size is 12 points. Singleton critical values use exact Student t at alpha 0.025 and the inherited degrees of freedom. Retain original counts computed from the full original candidate family. No separate extra responses are bought for the path. Development simulation-validation data and audit calibration are research costs, not hidden deployment measurements.

## Tests

Check convex constraints and all anchors; weight bounds, deterministic fallback and observable-only routing; independent fit/audit/test streams; no response-based weight changes; poisoning of unpurchased audit entries; counts, degrees of freedom, exact t quantiles, unique cost ledger; noise-contract scope; phase seed separation; immutable baseline digests; and final-start refusal on an existing receipt.

## Protocol lock and final evaluation

Before final, lock code, protocol, selected weights/router, test result, exact package versions, registered seed file, baseline manifest, comparison family and outputs from development/selection. Root review is required before opening final seeds. A final-start receipt is created exclusively and cannot be replaced. It records protocol-lock SHA256 and final seeds. Final seed results are never used to revise the implementation.

## Statistical family and promotion gates

The primary family contains exactly two seed-paired contrasts: safe hierarchical path versus v12 fixed Gray7 under IID (nominal and 1.5-scale averaged) and correlated Gaussian. Average 12 cells and the declared noise modes within seed; final n=16. Save paired means, differences, pointwise 95% t intervals, two-sided paired t and exact sign p values, Holm adjustments, wins/ties/losses, and the Bonferroni one-sided 95% upper bound for candidate minus 0.99 times reference. Promotion requires that practical bound below zero, Holm t p<0.05, at least 1% mean MAE gain, all information/cost/constraint checks, and harmful-adoption calibration gates. Secondary methods and stress modes are diagnostic and do not change the primary family.

Independent calibration uses 20,000 fresh Gaussian noise trials per mode and beneficial, near-zero, and adversarial fixed truth geometries. Seed 17500103 is separate from all registered phases. Compare Gray7 and the locked safe path on identical trial noise; save exact-binomial rate intervals and a paired one-sided 95% upper bound on excess harmful-adoption rate. Preregister excess-rate tolerance 0.005 and apply it to near-zero/adversarial geometries in valid IID/correlated contracts. Stress modes remain explicitly outside the certificate assumptions. Calibration truth geometries share noise and do not multiply the independent trial count.

## Fallback, limitations and artifacts

Any failed gate retains v12. A finite-menu Gaussian MSE audit is not a continuous-domain or hardware guarantee. Development stratum supervision and observable routing are evaluated under the declared simulator only. Store raw per-cell/seed metrics, pre-audit model/weight locks, certificate and purchase ledgers, router/weight diagnostics, continuous-domain harm, calibration summaries/trials, independent statistics, final decision, a source/results manifest, and a reproducible command log.

## Pre-final implementation review addendum

Development and selection candidate outputs already existed when the final preservation review found several historical diagnostic controls missing from the new runner. The original weighted focused audit, legacy block3, target108 block3, target72 block3, and target36 unchecked controls are restored. For development/selection they are written to separate baseline-supplement directories using the same registered seeds, with zero added independent samples. The original primary rows, fitted registry, seed sets, thresholds, and final family remain unchanged. Final execution includes these controls in its first pass. This is baseline completeness work, not candidate reselection. The original unchecked controls are Gray7 fits.

The paired excess-harm calibration bound is concretely the exact Clopper-Pearson upper bound for positive discordances, ignoring negative discordances conservatively, with Bonferroni correction over all required near-zero/adversarial comparisons. The original 0.005 tolerance and all performance thresholds are unchanged.
