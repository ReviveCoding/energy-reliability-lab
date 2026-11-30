# Physical v15 pre-final handoff

Branch: `v15/physical`. Worktree:
`/workspace/scratch/ff558324e430/energy_work/worktree-v15-physical`.
The source revision and exact artifact hashes are recorded in
`artifacts/v15/physical/READINESS_ARTIFACT_MANIFEST.json`.

## Readiness outcome

The observable hard-tree algorithm, loss objective, seed-cluster leaf guards,
leave-one-seed stability, continuous physical constraints, audit isolation and
all original strong baselines are implemented. Eighteen contracts pass.
Development and selection each contain 12 registered new seeds and 31,680
performance rows. Independent reconstruction passes on every row and all 864
new-method routes in each phase. The 762 historical baseline files and all
1,123 locally present immutable prior files retain their original bytes.

| Phase | Contract | Selected MAE kWh | v12 MAE kWh | Relative change | Paired result |
|---|---|---:|---:|---:|---|
| Development | IID | 0.027720039550565373 | 0.027720039550565373 | 0% | 12 ties, Holm p=1 |
| Development | Correlated | 0.026705160189688937 | 0.026705160189688937 | 0% | 12 ties, Holm p=1 |
| Selection | IID | 0.026546548719170000 | 0.026546548719170000 | 0% | 12 ties, Holm p=1 |
| Selection | Correlated | 0.027986953744652196 | 0.027986953744652196 | 0% | 12 ties, Holm p=1 |

Both guarded trees learned exact Gray7 root leaves. Selection chose depth one
under the registered tie rule. The actual unguarded diagnostic learned splits,
but its limited apparent gains did not support the registered shrinkage guards.
Neither selectable method meets the unchanged 1% practical improvement gate.
This outcome is preserved without retuning. The method can remove the v14 soft
router loss by preserving Gray7, but no gain beyond Gray7 has been established.

Calibration passes all 30 required comparisons. Its maximum simultaneous
excess-harm upper bound is 0.0019151948005344875, below 0.005. The calibration
uses 20,000 draws per noise mode and separate calibration entropy; its scope is
fixed harmful geometries, not continuous MAE or hardware safety.

## Checks and source preservation

Executed: original baseline preflight and smoke, 18 new contracts, one debug
smoke seed, 12 teacher/development seeds, 12 selection seeds, registered harm
calibration and both independent phase verifications. The only post-execution
source amendment was verifier reporting: deriving contract/global promotion
decisions and separating a Gray7 leaf from outside-support fallback. The prior
verifier, tests and original execution hashes are preserved in
`prefinal_reporting_amendment/`. The experiment runner, model, protocol, plan,
parameters and raw data were not changed after the experiments.

The protocol lock contains source/dependency/seed/statistical definitions and
all pre-final artifact hashes. The current source tests match that lock. The
runtime separately rechecks the entire local prior snapshot and exact versions.
Training used 147,456 offline simulator validation pairs and eight independent
teacher audit draws per primary noise mode. This offline information is
disclosed separately from the unchanged 144 deployment-pair budget.

## Final and reproduction

At this handoff the 24 final seeds are untouched. Root readiness review is the
remaining operational checkpoint; the user already authorized evaluation.

```bash
python3 -B v15/physical/run.py --phase validate-lock
python3 -B v15/physical/run.py --phase final --review-approved
python3 -B v15/physical/verify.py --phase final
```

The final runner creates an exclusive receipt and cannot run final twice. Root
can execute the commands directly in this worktree after review. Use a new log
path, since changing a locked pre-final log would invalidate the lock. Following
delivery, any verifier reproduction belongs in a separate copy because it
writes derived tables. Never rerun scientific final sampling in the delivery.

Exact historical v13 cellwise source remains unavailable. No Windows scientific
run, independent battery hardware, or population MAE certificate is claimed.
Final results will be added in separate final documents, leaving this pre-final
record unchanged.
