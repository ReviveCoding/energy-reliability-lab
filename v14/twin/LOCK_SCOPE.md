# Twin v14 lock scope and readiness snapshot

The pre-final readiness manifest was captured at 2026-11-30 11:58:19 UTC. It contains 343 files totaling 467,752,534 bytes and contains no final or prepared-final files. The readiness handoff and claims describe that completed development/selection state. Root subsequently started the authorized once-only final evaluation. Its results will be reported in a separate final handoff after verification.

## Governing v14 experiment fields

The actual v14 seed lists are the top-level `seed_registry` in `artifacts/v14/twin/protocol_lock.json`, which copies `config/v14_seed_registry.json:twinresolve_interval`.

| Stage | Count | First seed | Last seed |
|---|---:|---:|---:|
| Development | 8 | 18200103 | 18201062 |
| Selection | 8 | 18300103 | 18301062 |
| Final | 16 | 18400103 | 18402158 |

The top-level `primary_family` contains selected-versus-direct on the controlled and external tracks. The v14 plan and verifier define the separate eight-contrast mechanism family. The fixed primary candidate is EW at eta 0.1. Candidate selection used development only and was not changed after selection.

The nested `frozen_config` retains the original v12 configuration along with the reused model/filter constants. Its inherited `development_seeds`, `final_seeds`, `selection`, `prepared_development`, `prepared_final`, `primary_pairs` and explanatory metadata describe v12 and are not the v14 execution instructions. The v14 runner uses its top-level registry, its fixed candidate list, the selected-parameters artifact, and its OPSD preparation implementation. The frozen configuration is preserved without rewriting historical metadata.

## Review and preservation

The scientific implementation is commit `112d0c8`. Commit `c5b1d56` changes only the independent verifier and its synthetic missing-evidence tests. The verifier correction followed read-only review before any final-target access; it does not alter the algorithm, parameters, target preparation, thresholds or raw results. Every previous development comparison field remained exactly unchanged.

An initial ad hoc reference-audit import resolved an inherited module name and stopped before its intended evaluation. The corrected reference audit replayed the bounded development reference solely as an implementation check. No development or selection experiment was repeated or altered because of that audit, and the replay does not increase the statistical sample count.

Root runs the supplied `start.py --check` immediately before final to rehash all imported historical files, in addition to the lock's precheck. The final runner also checks current v14 source, environment, selected parameters and prepared-model hashes, and creates an exclusive start receipt before loading the held-out target values. Locked source and the plan remain unchanged during final execution.
