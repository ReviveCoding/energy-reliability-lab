# PhysicalTwin-Audit v14

The observable hierarchical Gray4/Gray7 path is implemented and validated on all registered development and selection seeds. The candidate did not improve on v12 Gray7 in these readouts. The prior default remains v12 Gray7. Final seeds have not been evaluated at this handoff.

## Algorithm and information boundary

`methods.py` imports the original constrained learners and audit equations without editing historical source. Development-only validation fits local, mechanism, shift and global convex Gray7 weights. A fixed 1:1 mixture pools each local weight toward the mean of its three parents. Eight leave-one-seed fits quantify stability.

At deployment, a fixed soft nearest-centroid router receives measured mean temperature and two coefficients from the purchased target fit. It receives no mechanism, degradation, noise-mode, audit-response or evaluation-response identifiers. Unsupported inputs and unstable nearest development strata return the exact full-target Gray7 model. Stable soft routing combines the safe development weights. The audit is requested only after this candidate is locked, and it chooses only lambda along the frozen-physics-to-candidate segment.

All fitted development strata passed the declared stability range. Thus the safe path and hierarchical path coincide on these supported readouts; the stability safeguard was also exercised with an intentionally unstable contract-test registry. Development support fallback was 1.0417%; selection support fallback was 0%. The explicit fallback does not prove improvement.

## Measurement and certificate contracts

| Contract | Target fit pairs | Audit pairs | Total pairs | Singleton degrees of freedom |
|---|---:|---:|---:|---:|
| IID Gaussian, unknown common variance | 108 | 36 | 144 | 24 |
| Correlated Gaussian, independent vectors | 72 | 72 | 144 | 5 |

The inherited four-candidate allocation is preserved before singleton reduction. Both singleton contracts retain nominal alpha 0.025 and exact Student t critical values. The correlated contract allows dependence within a 12-point observation vector; its six vectors are independent. The empirical certificate concerns the fixed 12-point menu MSE only. It does not certify continuous MAE or hardware safety.

Every original executable v12 control is retained: frozen physics, full target joint/block6 family audits, fixed Gray7 singleton, weighted focused audit, legacy joint/block3, target108 block3, target72 block3, and unchecked Gray7 fits with 36/72/108/144 pairs. The target72 block3 arm costs 108 pairs and is explicitly a replication-cost ablation. The v13 cellwise source was not supplied. `cellwise_observed` is an independent observable-feature diagnostic and is never described as exact v13 reproduction.

See `PHYSICAL_CONSTRAINTS.md` for the continuous-box convexity and anchor argument.

## Development and selection evidence

Each independent observation below is one seed after averaging 12 internal conditions and the contract's prespecified noise modes. IID combines nominal and 1.5-scale Gaussian modes; correlated uses the correlated Gaussian mode. The remaining noise modes are stress diagnostics.

| Phase | Contract | Seeds | Safe MAE | Gray7 MAE | Relative change | Wins / ties / losses | Holm t p |
|---|---|---:|---:|---:|---:|---|---:|
| Development | IID | 8 | 0.02795730 | 0.02740807 | +2.0039% | 2 / 0 / 6 | 0.104096 |
| Development | Correlated | 8 | 0.02716952 | 0.02652574 | +2.4270% | 1 / 0 / 7 | 0.047650 |
| Selection | IID | 8 | 0.02787626 | 0.02729596 | +2.1260% | 1 / 0 / 7 | 0.011881 |
| Selection | Correlated | 8 | 0.02726224 | 0.02694359 | +1.1827% | 1 / 0 / 7 | 0.263678 |

Lower MAE is better. The selection IID difference is positive, so its small p value supports worse performance, not promotion. Both practical improvement gates fail. No candidate parameters, thresholds or comparison families were adjusted using these readouts.

The original primary results contain 10,080 rows per phase. A pre-final baseline inventory review added 3,360 diagnostic control rows in a separate supplement for each phase. They reuse the existing seeds and add zero independent observations. The independent verifier confirms that the primary statistics are exactly unchanged. The final runner includes the complete 13 IID and 15 correlated arms from its first pass.

## Independent calibration and validity checks

Calibration seed 17500103 is separate from development, selection, final and contract-test seeds. For every noise mode, 20,000 independent trials are shared across beneficial, near-zero and adversarial fixed geometries and each distinct safe hierarchy weight. Gray7 and candidate paths use paired noise. Saved artifacts contain individual harmful-adoption indicators, audit-event failures and true menu differences.

All 60 required near-zero/adversarial contract comparisons pass the preregistered excess-harm tolerance of 0.005. The largest simultaneous 95% upper bound is 0.001366419. The bound is a conservative exact-binomial upper bound on positive paired discordance probability, with Bonferroni adjustment; negative discordances are ignored. This finite-template diagnostic does not establish a uniform bound for the entire soft-routing continuum. Exact Gaussian singleton validity for any independently fixed direction is inherited separately from the audit contract.

Fifteen contract checks pass. The independent verifier confirms exact 144-pair primary budgets, unique query ledgers, purchased-observation backing, pre-audit locks, zero covered-event harms, exact anchors and nonnegative constraint slack within numerical tolerance. All 762 historical source/evidence files retain their original digests. No empirical continuous-MAE harm versus frozen physics occurred for Gray7, hierarchical or safe methods in development/selection. These zero observed counts are not a population harm guarantee.

## Provenance and limits

This is a controlled simulator experiment. The hierarchy used 98,304 noise-free simulator validation pairs offline, shared across contracts. These are explicitly recorded research supervision, not free deployment labels. Model fits still use their charged target/source observations. Exact v13 replay remains `NOT_VERIFIED_PENDING_ORIGINAL_SOURCE`. No real-device or deployment claim is made.

The first independent development-verifier invocation raced with the final calibration NPZ write and failed with `BadZipFile`. Its log is preserved. The verifier now requires the completed calibration receipt; it was rerun on the same saved evidence after completion. No experiment or final seed was rerun to resolve that file-read issue.

## Reproduction

Python 3.12.14; numpy 2.3.5; scipy 1.17.0; pandas 2.2.3; scikit-learn 1.8.0; joblib 1.5.3; threadpoolctl 3.6.0. The runner enforces one BLAS/OMP/MKL/NumExpr thread. Use a clean output tree for reproduction; the commands deliberately refuse to overwrite experiments or final receipts.

```
python3 -B v14/physical/tests.py
python3 -B v14/physical/run.py --phase development
python3 -B v14/physical/run.py --phase selection
python3 -B v14/physical/run.py --phase calibration
python3 -B v14/physical/verify.py --phase development
python3 -B v14/physical/verify.py --phase selection
python3 -B v14/physical/run.py --phase lock
python3 -B v14/physical/run.py --phase validate-lock
```

The existing development/selection artifacts additionally record the historical completeness supplement commands, which are unnecessary for a fresh run of the completed source:

```
python3 -B v14/physical/run.py --phase baseline-supplement --supplement-phase development
python3 -B v14/physical/run.py --phase baseline-supplement --supplement-phase selection
```

After parent review, the single final pass is:

```
python3 -B v14/physical/run.py --phase final --review-approved
python3 -B v14/physical/verify.py --phase final
```

The first command creates `artifacts/v14/physical/final_run_started.json` exclusively before evaluating a final seed. A pre-existing receipt blocks a second attempt. Source, protocol, dependency, selected-parameter, baseline and development-artifact digests are validated before and after evaluation. The parent is responsible for approving this review checkpoint and preserving the artifact bundle.

## Artifact map

All generated evidence is under `artifacts/v14/physical/`: selected hierarchy/router, development supervision arrays and index, exact test results, per-cell/seed metrics, purchase/query ledgers, pre-audit coefficient locks, routes, certificate bounds, independent statistics and calibration trial arrays. Small summary evidence is tracked with the branch; full raw files are available in the worktree for delivery. `HANDOFF.md` records the final readiness manifest and commit context.
