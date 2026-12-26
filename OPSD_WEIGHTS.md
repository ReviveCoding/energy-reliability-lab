# TwinResolve v14 and v15 OPSD forecasting models

Run the frozen hourly grid-import forecasts used by the TwinResolve interval experiments. Sites 5 and 6 belong to v14, sites 3 and 4 to v15. Each site has its own fitted model and calibration constants.

## Files and integrity

The four JSON files include the original base values, 100 regression trees each, residual corrections, scales, estimator hashes and expected center hashes. Positive-infinity tree cutoffs are encoded as the largest finite float for finite or missing input values. The [v14 final inventory](artifacts/v14/twin/prepared_final/PREPARATION.json) identifies both v14 models. The [v15 lock](artifacts/v15/twin/protocol_lock.json) identifies the two estimators that [the final run](v15/twin/external.py) loads from development. Their corrections come from the [final preparation](artifacts/v15/twin/prepared_final/PREPARATION.json). The archive excludes consumption readings, per-hour targets and serialized Python objects.

Open Power System Data (2020), [Household Data, version 2020-04-15](https://data.open-power-system-data.org/household_data/2020-04-15/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Primary data from CoSSMic. The study converts cumulative imports to hourly increments and applies the registered missing-data rules.

Download [twinresolve-opsd-weights-v1.zip](https://github.com/ReviveCoding/energy-reliability-lab/releases/download/opsd-weights-v1/twinresolve-opsd-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/energy-reliability-lab/releases/download/opsd-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/twinresolve-opsd-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use Python 3.12. From the root of this release, the first inference command evaluates an all-zero feature row. The second accepts prepared inputs. The last commands evaluate the four household blocks from the source CSV.

~~~sh
python -m pip install numpy==2.3.5 pandas==2.2.3
python infer_opsd.py weights --site 3
python infer_opsd.py weights --site 5 --features rows.json
curl -fLsS https://data.open-power-system-data.org/household_data/2020-04-15/household_data_60min_singleindex.csv -o opsd.csv
for site in 3 4 5 6
do
    python infer_opsd.py weights --site "$site" --evaluate opsd.csv
done
~~~

The input file contains a JSON array of rows in the 23-column order described in [the household feature guide](WEIGHTS.md). A JSON null denotes a missing value. Outputs are hourly grid imports in kWh. During replay, the scorer checks the original file hash, preserves the UTC clock and filters interpolated cumulative readings, negative increments and missing readings. The most recent eligible target is 24 hours old at issue time. The calendar lookup table fixes platform differences at tree thresholds.

| Version | Site | Evaluation period (UTC) | Observed hours | Base MAE (kWh) | Adjusted MAE (kWh) |
| --- | --- | --- | ---: | ---: | ---: |
| v14 | 5 | 2018 | 5,962 | 0.141106 | 0.131163 |
| v14 | 6 | 2018 | 2,351 | 0.192526 | 0.189149 |
| v15 | 3 | January through June 2017 | 4,344 | 0.255995 | 0.263041 |
| v15 | 4 | January through June 2017 | 4,288 | 0.253254 | 0.263389 |

For the exact center check, the scorer hashes the entire ordered little-endian float64 array, including the 24 warm-up hours per site. A matching run returns `exact_center_match=true`. To evaluate the subsequent interval policies, follow the [v14 handoff](v14/twin/FINAL_HANDOFF.md) and [v15 reproduction protocol](v15/REPRODUCE.md) under their original target masks and simulated release scenarios.

## Verification scope

On the original hourly data, all 26,304 forecast centers, including warm-up hours, matched the archived float64 arrays byte for byte. The 16,945 observed evaluation hours exclude warm-up and missing targets. Median residual correction reduced point MAE at sites 5 and 6 and increased it at sites 3 and 4. These checks cover the underlying point forecasts. The interval policies have separate scores.
