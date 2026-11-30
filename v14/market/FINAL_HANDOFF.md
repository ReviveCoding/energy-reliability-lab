# MarketForge-QTR-Energy v14 final handoff

## Decision
Keep `v11_input`. The prespecified `exponential_eta0.1` controller completed its one registered final evaluation and failed four promotion gates. No alternative controller is selected from the final outcomes. The roughly 16% selection improvement on previously exposed Tetouan zones did not generalize to these two fresh German household sites.

The candidate's final MAE is 0.1188826256 kWh, versus 0.1187598988 for v11 input and 0.1183609831 for the raw residual endpoint. It is 0.10334% worse than v11 input and 0.44072% worse than raw residual. This result supports retaining the declared default. Failure to show a difference against v11 input does not establish equivalence.

## Primary evidence
Sixteen paired computational seeds are the independent units specified by the protocol. The two sites are averaged inside each seed, and the four simulated information paths are weighted inside each site. There are two independent new households. Neither paths, timesteps nor repeated training seeds create additional household replication. Intervals below are pointwise 95% Student t intervals on paired native differences. Holm correction covers the two registered paired t contrasts.

| Reference | Reference MAE kWh | Selected MAE kWh | Relative harm | Paired difference kWh | Difference 95% CI | Holm p | W/T/L |
|---|---:|---:|---:|---:|---|---:|---|
| v11_input | 0.1187598988 | 0.1188826256 | +0.10334% | +0.0001227268 | [-0.0000429225, +0.0002883760] | 0.13515301 | 4/0/12 |
| residual_endpoint | 0.1183609831 | 0.1188826256 | +0.44072% | +0.0005216425 | [+0.0003402274, +0.0007030577] | 3.8598911e-05 | 1/0/15 |

Against v11 input, unadjusted paired t p is 0.1351530 and exact sign p is 0.0768127. Against raw residual, unadjusted paired t p is 0.0000192995 and exact sign p is 0.000518799. The significant raw-residual contrast is adverse to the candidate. Its significance indicator is not evidence of improvement. Candidate/reference values and differences for all 16 seeds are preserved in `artifacts/v14/market/final/primary_paired_seed_rows.csv`.

### Promotion gates

| Gate | Requirement | Observed | Result |
|---|---|---|---|
| v11 improvement | At least 0.5% | 0.10334% harm | Fail |
| Raw residual harm | At most 0.1% | 0.44072% harm | Fail |
| Registered significance | Both primary Holm p below 0.05 | v11 0.135153; raw 0.000038599 in adverse direction | Fail |
| Domain/state harm | At most 1% | 1.47914% worst harm | Fail |
| Matched direct HGB | Same features, rows, weights, 64 iterations and 3 leaves | Verified in all 32 cases | Pass |
| Maturity and causal information | No premature target updates | 797,856 events independently checked | Pass |
| Fresh-site and source locks | New sites, complete preregistration, untouched source | Verified | Pass |

The worst harm is residential6 in unavailable state 2 versus raw residual: candidate 0.139918 kWh versus reference 0.137879 kWh, a 1.47914% increase. This is the only registered domain/state cell above 1%. All other registered cells remain in `domain_state_harm.csv`; none was removed after results.

## Fresh-site scope and physical units
Source: [Open Power System Data household_data, version 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), CC-BY-4.0. The publisher's hourly table contains the last cumulative kWh reading within each bucket. Targets are adjacent observed differences. Both endpoints must be finite and unmarked by publisher interpolation, and negative resets are excluded. Availability is bucket start plus one hour. Input histories use a complete UTC grid and causal input-only forward fill; targets are never filled.

The CSV SHA256 is `15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60`. Training, validation and the held-out window were fixed to 2016, 2017 and 2018 UTC before values/performance inspection. A quality-only rule selected the first two of residential1 through residential6 with at least 1,000 eligible origins in every partition. Only residential5 and residential6 qualified.

The actual eligible held-out observations cover the following portions of the locked 2018 window. The study does not claim 12 complete months per household.

| Site | Eligible targets | First issue UTC | Last issue UTC | Selected MAE kWh | v11 MAE kWh | Raw residual MAE kWh |
|---|---:|---|---|---:|---:|---:|
| DE_KN_residential5 | 5,962 | 2018-01-01 00:00:00+00:00 | 2018-09-06 12:00:00+00:00 | 0.1060542045 | 0.1061888214 | 0.1061740188 |
| DE_KN_residential6 | 2,351 | 2018-01-01 00:00:00+00:00 | 2018-04-08 22:00:00+00:00 | 0.1317110467 | 0.1313309763 | 0.1305479473 |

A separate post-unlock calculation reconstructed every saved target directly from the original publisher CSV for both sites, without importing the adapter or experiment runtime. Every cumulative difference matched exactly, with zero publisher-imputed target endpoints. Original clock gaps remained: one gap for residential5 and none between eligible residential6 rows.

These two sites are a convenience sample. Seed uncertainty is conditional on these fixed sites and eligible periods. TwinResolve-Interval may share the same sites; its results do not add independent population replication. Availability paths are simulations, not a historical real-time release archive. No general household-population, deployment, cost-saving or safety guarantee follows.

## Preserved controls
All original strong controls remain saved, alongside every registered controller and the fixed selected-policy alias. The following are descriptive final mean MAEs. No new adoption decision is made from their ranking.

| Method | Mean MAE kWh |
|---|---:|
| legacy_full | 0.1213109681 |
| legacy_early | 0.1214231998 |
| v11_input | 0.1187598988 |
| v11_endpoint | 0.1183437220 |
| residual_endpoint | 0.1183609831 |
| residual_global | 0.1184509920 |
| residual_recent_guard | 0.1200379751 |
| direct_endpoint | 0.1177479662 |
| selected_policy | 0.1188826256 |

Residual and direct HGB controls use exactly the same information and model budget within each domain; only target representation differs. The full ensemble combines existing experts, so this control does not imply equal deployed model count between the ensemble and a single HGB. The global/recent guards are the included v12 implementations. An exact v13 replay remains NOT VERIFIED because the original source archive is unavailable.

## Implementation and verification
The implementation retains the original 51,200-update upstream, four information paths, full/early legacy, v11 input/endpoint, the small residual endpoint and direct-target HGB. New aggregation compares exponential, fixed-share and state-pooled weights with a bounded recent scalar residual correction. Every controller keeps the 20% full-legacy floor, an exact legacy fallback and the explicit zero-correction action. Updates use saved issue-time forecasts and only matured labels. The external network has 16 inputs and 19 HGB features, with primary log1p energy plus two constant-zero auxiliary target slots; all compared controls share these exact inputs and labels.

Twenty-one contract tests pass. Independent verification reconstructs every final per-seed and state MAE, confirms all 32 cases and 15 saved methods per case, verifies all 797,856 maturity events and matched direct/residual receipts, and checks all 762 immutable historical files. All 15 sealed source files remain byte-identical. A second agent's read-only review found no blocker and independently reconstructed a complete selection case with zero discrepancy.

The conditional selection result was 16.5684% improvement versus v11 and 16.8165% versus raw residual, using eight seeds on three old Tetouan zones. It was diagnostic evidence, not external validation. Final code, adapter, candidate, thresholds, family and selected parameters remained fixed when fresh-site results became visible.

## Runtime and execution record
The registered final ran once from 2026-11-30T11:48:11.030359+00:00 through 2026-11-30T11:55:40.205700+00:00, taking 449.175 wall seconds. Mean shared-baseline fitting time was 7.552503 s per site/seed; selected online aggregation added 1.023354 s. Mean residual/direct HGB fit times were 0.121612/0.124715 s, and all-row prediction times were 0.119742/0.131185 s. These separate scopes are retained in `runtime_comparisons.csv`. Numerical libraries used one thread.

Source commit: `7cc855115d6eeb0aefccb87077dabdff8483cf24`. Implementation commit: `e7b1414`; final seal commit: `de184be`. Pre-final lock SHA256: `7625ace3f80ba0985d1fefe065784ca56db7ced46fd94358c48a2336dfdc57d8`. Environment: Python 3.12.14, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0 on Linux-6.18.57-x86_64-with-glibc2.41.

The root readiness review is saved in `artifacts/v14/market/ROOT_READINESS.json`; the exclusive final start receipt and completion receipt link to the same protocol lock. The completed-run guard refuses a second execution.

Executed command from the project worktree:

```bash
python3 -B v14/market/run.py --phase final --confirm-locked-final --external-source ../external_opsd/household_data_60min_singleindex.csv
python3 -B v14/market/verify.py --phase final
```

Run independent reconstruction and baseline verification in a separate reproduction copy. The project verifier rewrites its derived audit tables:

```bash
python3 -B v14/market/verify.py --phase final
python3 -B start.py --check
```

## Delivery evidence
`FINAL_SUMMARY.json` provides the structured result, source/environment/commands, all gates and domain scope. `CLAIMS_FINAL.md` records accepted, rejected and NOT VERIFIED statements for integration into the shared ledger. `artifacts/v14/market/ARTIFACT_MANIFEST.json` hashes every project artifact, including all final raw forecasts, maturity ledgers, weights, transition records, per-case receipts, baseline caches and phase summaries. Its own digest is supplied separately with the commit handoff. The manifest also records source/document and external-input fingerprints. Raw artifacts remain unchanged; only new final delivery documents and compact evidence are committed.
