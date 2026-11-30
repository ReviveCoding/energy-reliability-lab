# ENERGY Reliability Lab v14

Version 14 contains five independently evaluated extensions of executable historical baselines.

| Directory | Project | Extension |
|---|---|---|
| `device/` | DeviceGuard-Sense | Monitoring-value estimation with a horizon-aware acquisition fallback |
| `market/` | MarketForge-QTR-Energy | Delayed aggregation of residual forecasting experts |
| `signal/` | SignalForge-QX-Acquire | Candidate-specific acquisition value under label delays |
| `physical/` | PhysicalTwin-Audit | Constrained Gray4/Gray7 mixtures selected before audit |
| `twin/` | TwinResolve-Interval | Delayed aggregation of direct and corrected prediction intervals |

Each project used 8 development seeds, 8 selection seeds, and 16 final seeds. All implementations completed final evaluation; none passed every requirement for changing its existing research default.

The [v14 final report](../docs/V14_FINAL_REPORT_KO.md) records the analysis. The [experiment contract](../docs/EXPERIMENT_CONTRACT.md) defines strong references and practical-effect requirements. Project directories contain implementation details, contract tests, and evaluation records.

Frozen v14 methods and selected fixtures are inputs to later comparisons. Preserve them when preparing a v15 replay. Use the [reproducibility guide](../docs/REPRODUCIBILITY.md) for release checks and the distinction between compact evidence and complete raw archives.
