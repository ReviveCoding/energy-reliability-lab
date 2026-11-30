# ENERGY Reliability Lab v15

Version 15 implements five follow-up methods on preserved historical baselines. Each project has independent development and selection stages, a pre-final source/configuration lock, a one-time final stage, and a verification record.

| Directory | Project | Method evaluated | Retained default |
|---|---|---|---|
| `device/` | DeviceGuard-Sense | Recent mature evidence for purchase suspension and revalidation | v12 horizon monitoring |
| `market/` | MarketForge-QTR-Energy | Matched direct experts and elapsed-time-aware delayed weighting | `v11_input` |
| `signal/` | SignalForge-QX-Acquire | Component acquisition-value estimates with a preserved fallback | v12 |
| `physical/` | PhysicalTwin-Audit | Observable loss-based routing with stability selection | `v12_gray7` |
| `twin/` | TwinResolve-Interval | Separately constrained lower and upper interval corrections | `latent_direct` |

Registered main stages use 12 development, 12 selection, and 24 final seeds per project. Final statistics contain 18 primary contrasts across seven prespecified Holm families. No candidate passed every replacement criterion, so all prior defaults remain.

Twin's external interval score decreased 5.9634% relative to latent direct, while controlled improvement remained below the practical requirement. Market improved average MAE but exceeded a household/state degradation limit. Device's mean objective gain was below the practical threshold and shifted-condition losses remained. Signal returned the exact frozen v14 policy; Physical returned the Gray7 endpoint.

Market and Twin share two OPSD household paths and a 2017 H1 temporal evaluation after historical household fitting. Releases are simulated; 24 calculation seeds do not represent 24 households.

Start with the [root overview](../README.md), [final report](../docs/V15_FINAL_REPORT_KO.md), and [primary comparisons](../artifacts/v15/integration/primary_comparisons.csv). Use the [release reproduction guide](../docs/REPRODUCIBILITY.md) for bounded checks. [The detailed reproduction procedure](REPRODUCE.md) preserves original-archive replay instructions and full-data prerequisites.

The `signal/frozen_v14/` directory is a fixed comparator input. Do not regenerate it as a v15 output or remove it when preparing a fresh replay.
