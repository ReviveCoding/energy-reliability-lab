# Claims Ledger

This ledger separates supported statements and claim boundaries by research checkpoint.

## v15 final evaluation, 2026-11-30

All five implementations completed their locked final evaluation with 12 development seeds, 12 selection seeds, and 24 final seeds per project. The primary analysis contains 18 paired contrasts in seven prespecified Holm families. No v15 candidate met every registered requirement for replacing its research default.

| Project | Supported v15 finding | Retained default and claim boundary | Evidence |
|---|---|---|---|
| DeviceGuard-Sense | `fresh_recent` reduced the cost-adjusted objective J by 0.0835624% versus v12 over the five declared synthetic conditions. | Retain v12: the 0.5% practical improvement was not met, and after-audit J remained 11.105540% worse than no-query. This is not a general safe-monitoring claim. | [Final verification](../artifacts/v15/device/final/independent_verification.json) |
| MarketForge-QTR-Energy | `time_direct_h168` reduced mean native-unit MAE by 0.5705233% versus v11 on the two fixed OPSD household series. | Retain `v11_input`: res3 fresh-state MAE was 1.8071941% worse than raw residual, above the 1% household/state limit. The mean gain is not a gain in every household or state. | [Final verification](../artifacts/v15/market/final/independent_verification.json) |
| SignalForge-QX-Acquire | `component_safe` selected the exact frozen v14 policy at every delay; absolute J reductions versus v12 were 0.0005078125 at delay 0 and 0.0008333333 at delay 96. | Retain v12: neither result met the required absolute 0.01 improvement, and the strict wrong-stop improvement was absent. Do not attribute the inherited v14 gains to a changed v15 policy. | [Final verification](../artifacts/v15/signal/final/independent_verification.json) |
| PhysicalTwin-Audit | The selected `safe_depth1` routes used Gray7 exclusively, giving exactly the Gray7 MAE under both registered Gaussian contracts. | Retain `v12_gray7`: the selected routing policy did not improve MAE. Physical constraints and audit validity do not establish a new performance gain. | [Final verification](../artifacts/v15/physical/final/INDEPENDENT_VERIFICATION.json) |
| TwinResolve-Interval | `tail_separate` reduced external interval score by 5.9634405% versus latent direct; mean lower and upper tail penalties fell 42.0328% and 4.2699%. The controlled score reduction was 0.0713660%. | Retain `latent_direct`: the controlled 0.5% practical-effect requirement and simultaneous practical-effect condition were not met. The external score gain does not establish nominal coverage or a tail-risk guarantee. | [Final verification](../artifacts/v15/twin/final/independent_verification.json) |

Market and Twin share the same two OPSD households, use each household's historical data for fitting, and simulate release timing. The 24 seeds are conditional algorithmic or release repetitions, not 24 households. Device, Signal, and Physical use the declared synthetic environments. These results do not establish production energy savings, trading profit, universal superiority, or new safety or coverage guarantees.

See the [v15 final report](V15_FINAL_REPORT_KO.md), [primary comparisons](../artifacts/v15/integration/primary_comparisons.csv), and [reproducibility scope](REPRODUCIBILITY.md). The historical findings below retain their own version, comparator, seed bank, and evidence limits.

## Historical v12 and v13 findings

### DeviceGuard-Sense

Supported:

- v12 horizon filtering reduced unusable/pending monitor purchases relative to monitoring without the horizon constraint.
- v13 boundary monitoring reduced monitoring volume but worsened macro J and after-shift performance relative to v12.

Do not claim:

- general safe monitoring;
- end-to-end household differential privacy;
- production sensor cost savings;
- protection against changes occurring after the latest audit.

### MarketForge-QTR-Energy

Supported:

- Under the reused household evaluation, the small residual HGB outperformed a matched direct-target HGB by about 0.71% MAE in v12, with matched inputs and model capacity.
- v13 global guard recovered part of the recent-guard loss but remained worse than the raw residual endpoint.

Do not claim:

- general multi-household improvement;
- residual learning is universally superior to direct learning;
- the guard has a formal risk certificate;
- energy savings or trading profit.

### SignalForge-QX-Acquire

Supported:

- v12 complete-plan acquisition improved long-delay J relative to earlier sequential policies under the declared simulator and costs.
- v13 certificate-distance reserve selected threshold zero and produced no policy change.

Do not claim:

- globally optimal acquisition planning;
- a new statistical certification theorem;
- uniform superiority across delay, operator, and shift worlds;
- real-service label cost savings.

### PhysicalTwin-Audit

Supported:

- v12 fixed singleton improved MAE relative to the same-budget multi-candidate audit under the declared Gaussian contracts.
- v13 cellwise singleton was a preregistered IID near-miss and inconclusive under correlated Gaussian noise.

Do not claim:

- unchecked target models are less accurate;
- continuous-domain or hardware safety is certified;
- harmful adoption probability is zero;
- the t or weighted testing principles are new.

### TwinResolve-Interval

Supported:

- v12 gating substantially reduced the external harm of the v11 correction but did not outperform latent direct.
- v13 asymmetric pair correction slightly improved the controlled track but worsened the external household track for all 16 seeds.

Do not claim:

- coverage or regret guarantees;
- real provisional/final publication-history validation;
- the v12 or v13 correction improves the direct interval baseline;
- 16 seeds represent 16 independent households.

## v14 final evaluation, 2026-11-30

The historical statements above retain their original scope. Statements about v13 are supported by the supplied historical reports; exact v13 source replay remains NOT VERIFIED because the identified original source/results archive is missing. v14 comparisons use the executable frozen v12 lineage and explicitly named earlier endpoints.

Every project has a separate branch and preregistered plan, eight development seeds, eight selection seeds, and sixteen final seeds. The 160 registry seeds are disjoint across projects and phases. Final evaluation followed a source, parameter, data and environment lock; no final result was used to choose another candidate. Implementation validity and performance promotion are separate conclusions.

| Project | Supported v14 finding | Final decision and limitation | Evidence |
|---|---|---|---|
| DeviceGuard-Sense | MPV-safe reduced macro J by 0.0127309% versus v12; strict maturity, actual cost and exact fallback checks passed. | Retain v12: the 0.5% practical improvement and Holm gates failed; after-audit shift harm versus no-query was 10.68284%. | artifacts/v14/device/final/independent_verification.json |
| MarketForge-QTR-Energy | The fixed residual-expert aggregate passed availability and matched direct/residual HGB budget checks. | Retain v11 input: on two new OPSD households, MAE increased 0.103340% versus v11 and 0.440722% versus raw residual; the latter adverse difference was significant in the primary Holm family. Development improvement did not generalize. | artifacts/v14/market/final/independent_verification.json |
| SignalForge-QX-Acquire | Paid-prefix empirical planning reduced J modestly; delays 0 and 96 met their Holm thresholds, primarily through fewer labels with unchanged mean terminal risk. | Retain v12: the practical 0.01 improvement, early-stop and stable/full-law conditions were not all met. Do not claim universal or conditional promotion. | artifacts/v14/signal/final/independent_verification.json |
| PhysicalTwin-Audit | The locked hierarchical path retained the original online 144-pair budgets, singleton audit and physical constraints. | Retain fixed Gray7: safe MAE was 2.286894% worse under IID and 1.801466% worse under correlated noise. Seven harmful-adoption method records occurred in one shared heteroscedastic condition, all outside the confidence event. | artifacts/v14/physical/final/INDEPENDENT_VERIFICATION.json |
| TwinResolve-Interval | Delayed EW reduced interval score 0.063408% on controlled data and 3.249922% on the fixed external households; both primary Holm tests passed. | Retain latent direct: controlled improvement missed 0.5%, and external upper-tail penalty increased 4.302071%, exceeding the 1% limit. | artifacts/v14/twin/final/independent_verification.json |

Market and Twin share the same two external households. Their sixteen seeds measure conditional algorithmic or simulated release randomness, not sixteen independent households or four independent household populations. Twin's provisional/final release schedule is simulated rather than a validated real publication archive. No v14 result supports production energy savings, a new certification theorem, uniform safety, zero harm probability, coverage guarantees, or universal superiority.

Full interpretation, units, confidence intervals, multiple-comparison families and provenance are in `docs/V14_FINAL_REPORT_KO.md`. The standalone integration audit is in `artifacts/v14/integration/INTEGRATED_VERIFICATION.json`.
