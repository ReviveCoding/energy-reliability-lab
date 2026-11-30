# PhysicalTwin-Audit v14 completed final handoff

Branch: `v14/physical`.

Worktree: `/workspace/scratch/ff558324e430/energy_work/worktree-physical`.

Root reviewed the implementation and completed the single locked final evaluation. All validity checks pass, but both final practical performance gates fail. The prior v12 Gray7 singleton remains the default. No code, plan, protocol, weight, threshold or comparison family changed after the pre-final lock.

The locked implementation commit is `2b328b27be04576105dc61aabb159b05f3ce4f21`. This follow-up commit changes only the nonlocked handoff/claims and adds final evidence.

## Scientific files

`plans/v14-physical-hierarchical-path.md` is the preimplementation plan with a transparent pre-final baseline-completeness addendum. New code is `v14/physical/methods.py`, `run.py`, `tests.py`, `verify.py` and `protocol.json`. The project README, continuous constraint proof and scoped claims provide context. No shared claims file, historical source, historical evidence or seed registry was edited.

## Verification and seed scopes

Fifteen contract checks passed on separate contract-test seed 17900103, plus input-only regeneration of development/selection banks. All eight registered development seeds and eight selection seeds completed with the full original 1024-pair test size, three mechanisms, four shifts and five noise modes. Supplemental original baseline controls reuse those seeds and add zero independent samples. Independent verification confirms 13,440 total performance rows in each phase, including 3,360 supplemental control rows. All 762 historical file digests are unchanged.

The safe path uses only observable pre-audit routing. Exact Gray7 fallback is enforced for an unstable nearest development stratum, unsupported inputs and invalid features. A strengthened fallback contract check did not change any of the 1,536 saved development/selection routing records. All development strata were stable, so the refinement changed no observed primary result. Final runtime is locked.

Calibration uses independent seed 17500103 with 20,000 trials per noise mode. The 60 required excess-harm comparisons pass at tolerance 0.005; maximum family-adjusted upper bound 0.001366419. The claim is explicitly limited to fixed geometric templates. Full trial arrays are retained.

The final pass used all 16 registered seeds and completed 26,880 performance rows, including all 13 IID and 15 correlated arms. Runtime was 41.697 seconds. Independent verification confirmed all pre-audit locks, exact ledgers, constraints and anchors, and all 762 unchanged historical digests.

## Primary readout

| Phase | Contract | Relative MAE change against v12 | Paired mean difference | Pointwise 95% CI | Holm t p | Wins / ties / losses |
|---|---|---:|---:|---|---:|---|
| Development | IID | +2.0039% | +0.000549228 | [-0.000146292, 0.001244748] | 0.104096 | 2 / 0 / 6 |
| Development | Correlated | +2.4270% | +0.000643782 | [0.000114266, 0.001173299] | 0.047650 | 1 / 0 / 7 |
| Selection | IID | +2.1260% | +0.000580301 | [0.000227961, 0.000932641] | 0.011881 | 1 / 0 / 7 |
| Selection | Correlated | +1.1827% | +0.000318658 | [-0.000301404, 0.000938719] | 0.263678 | 1 / 0 / 7 |
| Final | IID | +2.286894% | +0.000632905 | [0.000399275, 0.000866536] | 0.0000734245 | 0 / 0 / 16 |
| Final | Correlated | +1.801466% | +0.000476788 | [0.0000798165, 0.000873760] | 0.0217618 | 4 / 0 / 12 |

Positive difference is worse. Both contracts reject promotion. The final family-adjusted practical upper bounds are +0.001143122 IID and +0.001137500 correlated, so neither supports the required 1% improvement. Exact v13 cellwise replay remains pending original source and is not replaced by a mislabeled reconstruction.

Seven final harmful-adoption method records occur in one shared condition: seed 17400103, no-order mechanism, temperature-and-degradation cell, correlated contract with heteroscedastic Gaussian noise. Both safe and v12 are among the affected methods, and the confidence event is false in every affected record. No covered-event harm occurs. This valid Gaussian tail event must not be reported as seven independent failures or as zero observed harmful adoption. Neither primary noise-mode family has a harmful adoption. Safe, hierarchical and v12 Gray7 have zero observed continuous-test MAE harm versus frozen physics.

## Locked evidence and artifacts

Protocol lock SHA256:

```
b44c2f86ad261546a033fe7a31c77ca00a3ff899a3e5ec67b0990a00b9b265d8
```

`artifacts/v14/physical/READY_MANIFEST.json` is the preserved pre-final readiness snapshot: 105 files and 95,228,989 bytes at that time, with `final_started: false`. It is historical and has not been relabeled as a final manifest. `FINAL_SUMMARY.json` records the completed decision and primary evidence. `ARTIFACT_MANIFEST.json` inventories the complete current artifact tree, excluding itself, with every file's byte size and SHA256. Preserve the entire artifact directory when integrating/delivering. Small summaries, final receipt and statistical tables are tracked in git.

The lock includes source, protocol, exact dependencies/thread settings, seed registry, selected parameters, test results, baseline digest and development/selection/calibration receipts. Validation recursively checks all files listed by those experiment receipts, not only the receipt JSON files.

## Commands already run

```
python3 -B v14/physical/tests.py
python3 -B v14/physical/run.py --phase development
python3 -B v14/physical/run.py --phase selection
python3 -B v14/physical/run.py --phase calibration
python3 -B v14/physical/run.py --phase baseline-supplement --supplement-phase development
python3 -B v14/physical/run.py --phase baseline-supplement --supplement-phase selection
python3 -B v14/physical/verify.py --phase development
python3 -B v14/physical/verify.py --phase selection
python3 -B v14/physical/run.py --phase lock
python3 -B v14/physical/run.py --phase validate-lock
```

All final invocations above completed successfully. The initial development verifier's incomplete-calibration read failure is preserved in `initial_verification_before_calibration_completed.log`; only artifact verification was rerun after the calibration completion receipt became available.

## Final commands already executed once by Root

From this worktree, using the locked Python environment:

```
python3 -B v14/physical/run.py --phase validate-lock
python3 -B v14/physical/run.py --phase final --review-approved
python3 -B v14/physical/verify.py --phase final
```

The final receipt is exclusive and prevents reruns. It records the same protocol-lock hash shown above and attempt 1. Final evaluation began at 2026-11-30T11:35:00.841340+00:00 and completed at 2026-11-30T11:35:42.529576+00:00. Do not execute the final command again. Root handles integration, the shared claims ledger and durable delivery.
