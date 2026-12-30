# ENERGY Reliability Lab

When is an extra measurement worth its cost? ENERGY Reliability Lab studies how sensor budgets, physical constraints and delayed observations change which forecast or prediction interval an energy system should issue.

The repository contains five related but independently evaluated projects. Each has its own information contract, acquisition or observation budget, strong reference methods, evaluation metric, and acceptance criteria. Experiments distinguish improvements in average loss from improvements in cost, calibration, and performance under changing conditions.

## Projects

| Project | Problem | Main methods | Evaluation |
|---|---|---|---|
| DeviceGuard-Sense | Decide when paid sensor observations and delayed labels are worth acquiring | Current-data audit gates, conditional purchase filters, horizon-aware monitoring, recent-evidence suspension | Prediction MSE, total information cost, cost-adjusted objective |
| MarketForge-QTR-Energy | Forecast household energy when inputs arrive on time, late, or not at all | Frozen forecasting banks, native-unit residual correction, matched direct predictors, delayed expert weighting | Native-unit MAE and household/state-specific degradation |
| SignalForge-QX-Acquire | Choose label batches while serving a forecast during label delays | Candidate certification, complete acquisition plans, early service, component value estimation | Expected log loss, waiting loss, current label requests, combined objective |
| PhysicalTwin-Audit | Adapt an energy-response model while retaining physical constraints | Constrained Gray4/Gray7 corrections, observation-budget allocation, independent Gaussian audits, observable routing | Continuous-response MAE, fixed-menu audit behavior, observation cost |
| TwinResolve-Interval | Issue useful intervals before final measurements become available | Latent-state forecasts, delayed calibration, direct interval decisions, separately constrained endpoint corrections | Interval score, width, coverage, lower/upper tail penalties |

These are ENERGY-specific research implementations. Their names do not imply direct inheritance of unrelated finance, fraud, or other similarly named repositories. See [project lineage](docs/PROJECT_LINEAGE.md).

## Current checkpoint: v15

Each project used 12 development seeds, 12 selection seeds, and 24 final seeds. The final analysis contains 18 primary contrasts in seven prespecified Holm families. Policies and statistical criteria were fixed before final evaluation; seed-level outcomes are the repeated units.

| Project | Selected v15 policy | Main final result | Retained research default |
|---|---|---|---|
| DeviceGuard-Sense | `fresh_recent` | Cost-adjusted objective improved 0.0836% over v12; practical-effect and shifted-condition requirements were not all met | v12 horizon monitoring |
| MarketForge-QTR-Energy | `time_direct_h168` | Mean MAE improved 0.5705% over v11; a household/state degradation limit was exceeded | `v11_input` |
| SignalForge-QX-Acquire | `component_safe` | Selection returned the exact frozen v14 policy; label-cost gains over v12 remained | v12 |
| PhysicalTwin-Audit | `safe_depth1` | Every selected route used the Gray7 endpoint; final MAE matched Gray7 exactly | `v12_gray7` |
| TwinResolve-Interval | `tail_separate` | External interval score improved 5.9634%; controlled improvement of 0.0714% did not meet the required practical effect | `latent_direct` |

All five implementations and final evaluations are complete. None of the v15 candidates satisfied every requirement for replacing its research default. This checkpoint preserves successful component results, unchanged baselines, and unsuccessful comparisons together. The full analysis is in the [v15 final report](docs/V15_FINAL_REPORT_KO.md), with [primary comparison data](artifacts/v15/integration/primary_comparisons.csv).

### Interpreting the v15 comparisons

The [report corrections](docs/V15_REPORT_CORRECTIONS.md) clarify three details that affect interpretation.

- An hourly target becomes available at the end of its bucket.
- The TwinResolve endpoint margin equals 0.00125 times the mean direct score in each window.
- PhysicalTwin trained the routing tree against continuous validation loss. The final test data were held out.

The [initial Windows checks](artifacts/v15/integration/windows/portability/) passed 92 of 94 cases. The [repeat checks](artifacts/v15/integration/windows/portability_v2/) passed all 94 after two test adapters changed. These are software checks, separate from the 18 primary contrasts.

## Selected cumulative results

The following results come from separate registered experiments. Their percentages are not additive and should not be treated as a single combined benchmark.

| Result | Comparator and scope | Evidence |
|---|---|---|
| Physical response MAE decreased 31.99% | v11 correlated Gaussian audit; the same 144-pair total observation budget as the previous audit policy; 16 final seeds | [v11 report](baseline/v11/physical/REPORT_KO.md) |
| Physical response MAE decreased 2.21% and 5.00% | v12 fixed-singleton versus multi-candidate audit, respectively IID and correlated Gaussian conditions, at the same total budget; 16 final seeds | [v12 report](baseline/v12/physical/REPORT_KO.md) |
| Current label requests decreased 16.72% | v12 delay-96 evaluation versus a fixed 512-label certified policy, with equal aggregate terminal and waiting losses; 16 final seeds | [Signal results](baseline/v12/signal/REPORT_KO.md) |
| Total information-purchase cost decreased 12.03% | v12 versus the v10 audit gate across five synthetic conditions; the cost-adjusted objective also decreased 0.17% | [Device results](baseline/v12/deviceguard/REPORT_KO.md) |
| Forecast MAE decreased 1.87% | v11 versus the full legacy forecasting method on a fixed household series; all 16 calculation seeds improved | [Market results](baseline/v11/market/REPORT_KO.md) |
| External interval score decreased 5.96% | v15 versus latent direct on two fixed household time series; mean lower and upper tail penalties decreased 42.03% and 4.27% | [Twin final metrics](artifacts/v15/twin/FINAL_METHOD_METRICS.csv) |

Device, Signal, and Physical use synthetic environments. Market's historical household targets were reused across versions. The v15 Market and Twin evaluations share two OPSD households, use each household's past data for fitting, and simulate release timing. Computational seeds do not represent additional households. Tail penalties are loss components, not failure probabilities, and interval-score improvement does not establish nominal coverage.

## Install and verify

The recorded scientific runtime is Linux with Python 3.12.14 and pinned NumPy, SciPy, pandas, scikit-learn, joblib, and threadpoolctl versions. No GPU framework is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B scripts/verify_release.py
python -B scripts/ci.py --output ../energy-ci-results
```

CI uses Python 3.12.14 on Linux and Python 3.12.10 on Windows, with the same dependency pins. The Windows job checks contract portability; it does not change the recorded scientific environment. On Windows, create the environment with `py -3.12 -m venv .venv` and use `.venv\Scripts\python.exe` for the Python commands. Use a new output directory outside the checkout for CI evidence. The runner executes bounded contract checks and audits the distributed compact statistical evidence. It does not rerun final performance experiments or claim to validate raw artifacts absent from the checkout.

See [reproducibility](docs/REPRODUCIBILITY.md) for environment settings, verification scopes, full-archive requirements, and replay precautions. The release manifest identifies the distributed files; historical experiment locks identify the original experiment inputs.

## Repository layout

| Path | Contents |
|---|---|
| `baseline/` | Historical scientific implementations, protocols, selected fixtures, reports, and validation records |
| `v14/`, `v15/` | Versioned implementations and contract tests |
| `config/` | Seed registries, data contracts, eligibility decisions, and source references |
| `plans/` | Experiment designs, comparisons, practical-effect requirements, and acceptance rules |
| `artifacts/` | Distributed compact results and verification records; not the entire raw archive |
| `docs/` | Research contracts, lineage, reports, attribution, and reproduction guidance |
| `scripts/` | Release verification, bounded CI, and historical evidence-audit utilities |
| `manifests/` | Integrity manifest for the release distribution |

## Data and evidence

External sources include UCI Appliances Energy Prediction, UCI Individual Household Electric Power Consumption, UCI Tetouan power consumption, and Open Power System Data. Attribution, units, preprocessing, and access requirements are documented in [data sources](docs/DATA_SOURCES.md).

A Git checkout contains source and compact evidence. Full model, prediction, acquisition-ledger, and calibration archives are separate research artifacts. Exact v13 replay remains unverified because the authenticated original v13 source/results archive was unavailable. Missing evidence is not replaced with reconstructed results.

For method or experiment changes, follow [contributing](CONTRIBUTING.md). Release changes are recorded in the [changelog](CHANGELOG.md).

## Pretrained weights and inference

Run the two base forecasts used in the final household evaluation for TwinResolve v10. Each model predicts mean active power in the coming hour. The scorer also applies the original median residual correction.

[Download the weights](https://github.com/ReviveCoding/energy-reliability-lab/releases/tag/household-weights-v1) · [Run inference and reproduce the checks](WEIGHTS.md) · [Inference code](infer_household.py)

## TwinResolve v14 and v15 forecasts

Run the frozen hourly grid-import forecasts used by the TwinResolve interval experiments. Sites 5 and 6 belong to v14, sites 3 and 4 to v15. Each site has its own fitted model and calibration constants.

[Download the weights](https://github.com/ReviveCoding/energy-reliability-lab/releases/tag/opsd-weights-v1) · [Run inference and reproduce the checks](OPSD_WEIGHTS.md) · [Inference code](infer_opsd.py)
