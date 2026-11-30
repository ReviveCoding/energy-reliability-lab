# MarketForge-QTR-Energy v14 final claims

## Decision
KEEP v11_input. The selected exponential_eta0.1 controller is implemented and evaluated, but is not promoted. No controller choice, fixed threshold, statistical family or default is changed using final results.

## Accepted

- The five requested comparison families are present: raw residual, included v12 global guard, exponential Hedge, fixed-share Hedge and state-pooled Hedge. Full/early legacy, v11 input/endpoint, direct HGB and recent guard remain available.
- The causal information, target maturity, matched direct/residual HGB, exact fallback, source preservation and seed separation checks pass. Independent verification checks 32 final cases,15 methods per case,797,856 maturity events and 762 immutable files.
- The fixed selected controller had approximately 16% conditional improvement on the existing Tetouan selection data.
- On the two new OPSD sites, the same controller has mean MAE 0.1188826256 kWh versus 0.1187598988 for v11 and 0.1183609831 for raw residual. Its harm is 0.10334% and 0.44072%, respectively.
- The raw-residual comparison is significantly adverse after the registered Holm adjustment (p 0.0000385989). The v11 comparison does not meet the significance requirement (p 0.135153).
- The worst registered state/domain harm is 1.47914% versus raw residual at residential6 unavailable state, above the 1% limit. All practical and validity gate results are retained.
- The development gain did not generalize to these two fresh sites and their eligible observations in the preregistered 2018 window.

## Rejected by this final experiment

- Promote the selected v14 controller over v11_input.
- Claim at least 0.5% final MAE improvement over v11_input.
- Claim raw-residual harm is within 0.1%.
- Claim all domain/state harm is within 1%.
- Use final rankings of other fixed candidates or the matched direct control to introduce an unregistered method switch.

## NOT VERIFIED

- Exact original v13 replay, because its source archive is unavailable. The included global guard is identified as v12.
- Equivalence to v11_input merely because the difference is nonsignificant.
- Generalization to a household population from two convenience sites. The inferential n=16 counts computational seeds conditional on those sites, not 16 households.
- Additional population replication from TwinResolve-Interval using these same sites.
- Full-year 2018 performance for both sites: eligible observations end on September 6 for residential5 and April 8 for residential6.
- A real-time publication-release archive, deployment readiness, business savings or general regret guarantees.

## Evidence

Primary contrasts and paired seed rows: `artifacts/v14/market/final/primary_comparisons.csv` and `primary_paired_seed_rows.csv`. Every registered harm cell: `domain_state_harm.csv`. Complete independent audit: `independent_verification.json`. Immutable code/protocol: `v14/market/pre_final_lock.json`. Original unit and calendar contract: `external_contract.json`. Complete raw evidence digests: `artifacts/v14/market/ARTIFACT_MANIFEST.json`.
