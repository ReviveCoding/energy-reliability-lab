# Physical v15 final handoff

## Outcome

Keep v12 Gray7. The observable hard-tree implementation and all required
validity checks pass, but the trained guarded policy is exactly Gray7. Final
accuracy improvement is 0% in both registered contracts. The unchanged 1%
practical improvement gates fail. No source, candidate, threshold, seed or
parameter was changed after selection or after final inspection.

Branch: `v15/physical`. Worktree:
`/workspace/scratch/ff558324e430/energy_work/worktree-v15-physical`.
The scientific source commit is `ba957cdc506511e138b16ae0654f327d4a066d99`.
The exact final artifact inventory and source bytes are recorded in
`artifacts/v15/physical/ARTIFACT_MANIFEST.json`.

## Two primary comparisons

The independent unit is one seed after internal averaging of the three
mechanisms and four operating cells. IID also averages nominal and 1.5-scale
Gaussian noise. The correlated comparison uses correlated Gaussian noise.
There are 24 registered final seeds, not 24 physical battery sites.

| Contract | Selected MAE kWh | v12 MAE kWh | Change | 95% CI of paired difference | Wins / ties / losses | Holm t / sign p |
|---|---:|---:|---:|---|---|---|
| IID | 0.027689035968676737 | 0.027689035968676737 | 0% | [0, 0] | 0 / 24 / 0 | 1 / 1 |
| Correlated | 0.027364220610369628 | 0.027364220610369628 | 0% | [0, 0] | 0 / 24 / 0 | 1 / 1 |

The family-adjusted practical upper bounds for selected minus 0.99 times v12
are +0.00029213688210172193 kWh and +0.0002903018090090773 kWh. Both must be
below zero for promotion. The zero-width difference intervals arise because
the two deployed policies are exactly identical; they do not establish a
positive improvement. Both primary performance gates fail and the global and
contract-specific decisions retain v12.

All 576 selected routing decisions reached a Gray7 leaf. There were zero
outside-support fallbacks. The learned primary trees genuinely contain only
the Gray7 root leaf. The unguarded diagnostic implementation did learn
observable partitions; the registered seed-cluster evidence guard did not
justify activating their shrinkage regions. This is an implemented method
whose fitted deployable result collapses to the incumbent, not a successful
accuracy advance beyond it.

## Controls and diagnostic interpretation

All original executable strong baselines and the frozen v14 selected historical
comparator were evaluated on the same new final seeds. The following relative
changes are against v12 and are descriptive diagnostics, outside the two
primary contrasts. They were not used to retune or replace the selected method.

| Method | IID MAE change | Correlated MAE change |
|---|---:|---:|
| Frozen v14 safe router | +2.140162% | +1.577906% |
| Unguarded point-depth2 | -0.337331% | -0.282248% |
| Fixed path weight 0.75 | +6.114003% | +5.912381% |
| Fixed Gray4 endpoint | +39.248431% | +38.437511% |
| Target144 unchecked | -18.911567% | -17.949041% |
| Frozen physics | +124.158403% | +126.819180% |

Preserving Gray7 removes the observed v14 routing loss on these seeds. The
diagnostic tree's small gains remain below the original 1% requirement and it
was never selectable. The unchecked fit spends the full budget on fitting and
has no deployment audit, so its lower MAE does not supply a certified replacement.
Noise and mechanism/cell breakdowns are saved with explicit post-hoc labels.
They are not independent replications or causal evidence.

## Validity, harm and physical constraints

The independent verifier imports no runner, learner or audit implementation. It
reconstructed all 63,360 final MAE/MSE rows from saved feature matrices and
deployed coefficients, all 1,728 routes of the three new methods, menu MSE,
deployment mixtures, the Gray7 endpoint, constraint slack and purchase ledgers.
The exact 144-pair and 288-rollout primary deployment budget, pre-audit model
locks, original Gaussian contracts, continuous model constraints and anchors
all pass. All 762 historical baseline files and 1,123 locally present immutable
prior files remain unchanged.

The independent calibration passes all 30 required comparisons, with 20,000
draws per noise mode. Its largest family 95% excess-harm upper bound is
0.0019151948005344875, below the unchanged 0.005 tolerance. This finite harmful
geometry calibration is separate from development and final seeds. It does not
establish a universal continuous-domain or hardware guarantee.

There are two harmful menu-adoption records across all controls and all noise
diagnostics. Neither belongs to the selected policy:

| Seed | Control and condition | Assumptions | Confidence event |
|---|---|---|---|
| 28401884 | IID legacy_joint, no_order, temperature_and_degradation, correlated Gaussian noise | Invalid IID noise contract | Did not contain truth |
| 28402706 | Correlated fixed Gray4, no_order, degradation_only, correlated Gaussian noise | Valid correlated Gaussian contract | Did not contain truth |

There are zero selected-policy harmful menu records, zero harm records when the
reported event contains truth, and zero selected continuous-MAE harm records
against frozen physics in this final sample. The audit's statistical estimand
remains conditional fixed-menu MSE. These observed counts are not a population
MAE or hardware safety certificate.

## Execution and evidence

Eighteen contracts pass. Development and selection used 12 new seeds each;
final used 24 new seeds exactly once after root review. The exclusive receipt
records attempt 1. The final run took 128.4332982670021 seconds, including all
controls, diagnostics and raw evidence writing. The environment was Linux with
Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0,
joblib 1.5.3 and threadpoolctl 3.6.0, with numerical thread settings fixed to one.
The Windows-oriented contract harness was separately checked on Linux by root;
no native Windows scientific result is claimed by this handoff.

Training disclosed 147,456 offline simulator validation pairs and eight
independent teacher audit draws per primary noise mode. The independent
verifier reconstructed all 1,440 path losses from the 288 teacher records.
This offline information is not counted as a deployment measurement or hidden
inside the original budget.

Primary evidence is `final/primary_per_seed.csv`,
`final/primary_comparisons.csv`, `final/INDEPENDENT_VERIFICATION.json`,
`FINAL_SUMMARY.json`, `final_run_started.json` and `ROOT_READINESS_REVIEW.json`
under `artifacts/v15/physical/`. Raw per-seed arrays, coefficients, query
ledgers, audit plans, certificates and locks are included in the full artifact
manifest. The exact pre-final manifest remains separately preserved.

The protocol lock SHA256 is
`9ef28b5a09fffb7f3b1021c18b6ff9b38366415ba171642456acb38201f12c88`.
Its source, parameters, dependencies and pre-final evidence remain unchanged.

## Reproduction and limitations

The completed scientific final must not be run again. To reproduce statistics,
create a separate copy containing the full artifacts and run:

```bash
python3 -B v15/physical/verify.py --phase final
python3 -B artifacts/v15/physical/FINAL_ANALYSIS_RECIPE.py
```

Both commands write derived reports, so they belong in that separate copy.
`python3 -B v15/physical/run.py --phase validate-lock` is read only and may be
used on the delivered evidence. A fresh scientific replication requires a new
registered protocol and new final seeds; it must not overwrite this evaluation.

Exact original v13 cellwise source is still unavailable. The result supports
retaining the executable Gray7 incumbent within the declared simulator and
audit contracts. It does not establish transfer to battery hardware, new
physical sites or noise outside those assumptions.
