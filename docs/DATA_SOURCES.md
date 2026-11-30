# Data sources and attribution

The repository distinguishes source measurements, synthetic evaluation environments, and simulated release processes. A real target series with simulated delays is not a historical operational outage or revision archive.

## External datasets

| Dataset | Role | Units and scope | Source and attribution |
|---|---|---|---|
| Appliances Energy Prediction | Historical empirical energy inputs | One low-energy house, 19,735 ten-minute records; appliance energy in Wh per period | Candanedo, L. (2017), UCI Machine Learning Repository, [DOI 10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G), CC BY 4.0 |
| Individual Household Electric Power Consumption | Historical Market and Twin evaluations | One household; active power in kW; 2009/2010 targets reused across versions | Hebrail, G. and Berard, A., UCI Machine Learning Repository, [DOI 10.24432/C58K54](https://doi.org/10.24432/C58K54), CC BY 4.0 |
| Power Consumption of Tetouan City | Historical three-zone development and diagnostic data | Three distribution networks; retain the original source's power-unit description | UCI Machine Learning Repository, [dataset 849](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city); retain publisher attribution and terms with redistributed copies |
| OPSD household data, 2020-04-15 | v14/v15 real-target household evaluations | Cumulative grid-import measurements; clean consecutive endpoints produce hourly kWh targets | Open Power System Data, [release 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), CC BY 4.0 |

Source records are preserved in [the Appliances data notes](../baseline/data/README.md), [its source manifest](../baseline/data/source_manifest.json), [the historical household source record](../baseline/v10/market/external_data/SOURCE.json), and [the v15 external contract](../config/v15_external_contract.json). Dataset licensing is distinct from licensing of this repository's code; this document does not grant a new code license.

## v15 household contract

MarketForge-QTR-Energy and TwinResolve-Interval share `DE_KN_residential3` and `DE_KN_residential4`. Eligibility was determined from registered observation-count, final-half coverage, and calibration requirements rather than forecast errors.

- Historical fitting uses permitted 2016 data according to each project's adapter.
- Development and selection evaluate the second half of 2016 with separate computational seeds.
- Final evaluation covers 2017-01-01 through 2017-07-01, exclusive of the endpoint.
- The calendar contains 4,344 hours. Final valid target counts are 4,344 and 4,288 for residential3 and residential4.
- Missing target hours remain on the calendar. Targets are not filled, and missing intervals are not compressed out of the time axis.
- Interpolated endpoints, resets, and negative meter differences are excluded under the registered rule.
- Release delays and biases are simulated. Native bucket availability and additional simulated release timing are separate concepts.

This is temporal evaluation after household-specific fitting, not zero-shot evaluation without household training history. The 24 final seeds quantify calculation and simulated-release variation conditional on the same two paths. Market and Twin must not be counted as four independent households.

See the [external contract](../config/v15_external_contract.json), [eligibility record](../config/v15_external_eligibility.json), and project adapters for exact time windows and masks.

## Synthetic environments

DeviceGuard-Sense uses a synthetic population with separated household identities and explicit sensor/query/label costs. Costs are simulator units, not observed household bills.

SignalForge-QX-Acquire uses a registered synthetic outcome environment with fitted candidates, paid label prefixes, certification, and delayed service. Current-episode label costs are distinguished from historical training and development inputs.

PhysicalTwin-Audit uses a constrained synthetic energy-response model and separately generated audit observations. Its Gaussian audit contracts concern a fixed 12-point menu. Continuous prediction MAE and actual equipment safety are different targets.

## Distribution and integrity

Source distributions contain code, attribution, selected fixtures, and compact evidence. Full datasets and model/prediction/ledger archives may require the separate authenticated research delivery. Follow publisher terms when acquiring or redistributing source data.

Preserve source filenames required by runners, download records, checksums, timestamps, masks, and attribution. Expected OPSD digests and the full-audit layout are documented in [reproducibility](REPRODUCIBILITY.md).
