# SignalForge-QX-Acquire v14 completed handoff

Branch: v14/signal. Source, model, selection, dependency environment, seeds and all prefinal artifacts were hashed before final generation. Source lock: 947310d0fc3bd9b095f06367d03828e8ff3eadb7be5cde7425e24138527fcbe1.

## Implementation

The paid-prefix-only planner uses a finite empirical trajectory belief, 32 neighbors, eight distinct training seeds, and separate expected-cost and upper-tail CVaR0.8 decisions. It enumerates the original two-stage complete plans at labels0 and32, preserves all eight original forecasting candidates and five-look certificate allocation, serves immutable certified snapshots while waiting, and falls back to exact v12 where support or predicted improvement is absent. Candidate value records split same-candidate fitting, already-certified selection and newly-enabled certification gains. These are operational attributions, not uniquely identified causal effects.

Historical training contains 96 reused development seeds, 960 cases, plus the eight newly registered development seeds. Inner rollout excludes the queried training seed in full. Selection and final observations never fit the belief. Selection chose CVaR at delay0 and expected-cost at delays24/96, enabling the safe wrapper at all three delays.

## Verification

Nine meaningful contract tests passed, including exact fallback, latent risk/scenario poisoning, unrequested future-prefix poisoning, fitting/audit independence, immutable delayed service, cost reconciliation, support and CVaR identities. An independent agent reviewed the scientific runtime before the source lock. The first test launch had an inherited module-name collision with a historical run.py; an explicit local import fixed it before the final lock. All subsequent tests passed. No historical source was changed.

Development and selection used eight seeds each. The final used16 registered seeds once, ten operator/world cells per seed, three delays and15 methods, for7200 metric rows. The15 methods retain fixed-certified, fixed-supervised, no-query and all original strong/latency/service comparison arms. The independent verifier imports no experimental controller. It recalculates seed means, nine primary contrasts in three Holm families, costs, paid requests, snapshots, fitting/audit roles and all762 historical hashes.

## Final result

| Delay | Safe J | v12 J | Difference | Pointwise95% CI | Holm p | Wins/ties/losses |
|---|---:|---:|---:|---|---:|---|
| 0 | 1.0909607092 | 1.0917224280 | -0.0007617188 | [-0.0014332384, -0.0000901991] | 0.03109988 | 9/7/0 |
| 24 | 1.0996591092 | 1.1012088736 | -0.0015497644 | [-0.0041101708, 0.0010106421] | 0.21654218 | 12/0/4 |
| 96 | 1.1188359625 | 1.1196367438 | -0.0008007812 | [-0.0012716468, -0.0003299157] | 0.00499028 | 9/7/0 |

The delay0 and96 differences are statistically detectable in the declared families, but neither reaches the0.01 practical improvement gate. The weak-prior wrong-stop gate does not pass, and stable/full-law aggregate J worsens slightly at delay24. Maximum operator/world mean harm is0.00730221, within0.02. Decision: retain v12, with no global or conditional promotion claim. No parameter or selection change followed final outcomes.

The fixed-supervised arm has no risk certificate. Its raw risk and baseline risk are stored; any risk-harm summary must derive their difference rather than treating an absent diagnostic field as zero. Historical bank requirements are reported separately from new purchased labels; delayed supervised service retains the inherited warm-start baseline.

## Commands and artifacts

From repository root:

```
python3 -B v14/signal/test_contracts.py
python3 -B v14/signal/run.py development
python3 -B v14/signal/run.py selection
python3 -B v14/signal/verify.py development
python3 -B v14/signal/verify.py selection
python3 -B v14/signal/run.py lock
python3 -B v14/signal/run.py final
python3 -B v14/signal/verify.py final
```

The first six commands document the completed pre-final workflow. Do not run the tests directly over the delivered locked TESTS.json, because its timestamp is part of the lock. Use an isolated copy for contract rechecks. The final command refuses an existing start receipt. For result-only replay, run verify.py final; it adds no independent samples. A full re-execution belongs in a new explicitly labeled reproduction copy, with the old final receipts preserved.

All raw cases, original audit rows, per-seed and per-case metrics, acquisition/service traces, candidate gain diagnostics, support, tests, locks and final receipts are under artifacts/v14/signal. ARTIFACT_MANIFEST.json inventories their hashes and sizes. The exact original v13 source is missing and its replay remains NOT VERIFIED. The evidence is conditional synthetic evaluation, not real-service savings, a global optimum, or a new certification theorem.
