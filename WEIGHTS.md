# TwinResolve v10 household forecasting models

Run the two base forecasts used in the final household evaluation for TwinResolve v10. Each model predicts mean active power in the coming hour. The scorer also applies the original median residual correction.

## Files and integrity

Each JSON model holds the initial prediction, 100 regression trees, the precomputed bias, residual scale, and the SHA-256 of its archived estimator. The two estimators match the [protocol lock](baseline/v10/twinresolve/protocol_lock.json). The third file contains deterministic calendar features. The download excludes Tetouan development models, household observations and pickle objects.

Source data from Hebrail, G. and Berard, A. (2006). [Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Minute-level observations are aggregated into complete hourly means for the replay.

Download [energy-household-weights-v1.zip](https://github.com/ReviveCoding/energy-reliability-lab/releases/download/household-weights-v1/energy-household-weights-v1.zip) and [SHA256SUMS](https://github.com/ReviveCoding/energy-reliability-lab/releases/download/household-weights-v1/SHA256SUMS) to a separate directory. From a clean checkout of this tag, run the following commands in a Linux shell. Set ASSETS to that directory and use an empty output directory.

~~~sh
ASSETS=/path/to/downloads
(cd "$ASSETS" && sha256sum -c SHA256SUMS) || exit 1
python -m zipfile -e "$ASSETS/energy-household-weights-v1.zip" weights
(cd weights && sha256sum -c CHECKSUMS.txt) || exit 1
~~~

## Inference and evaluation

Use a clean checkout. The inference path requires NumPy and pandas. Run these commands from the repository root.

~~~sh
python -m pip install numpy==2.3.5 pandas==2.2.3
python infer_household.py weights
python infer_household.py weights --block household_2010_summer --features rows.json
~~~

With no input, the winter model uses a synthetic all-zero feature row. The raw and adjusted outputs are about 0.923046 and 0.737912 kW. A feature file is a JSON array of rows in the order returned by `household_features` in the inference script. Use JSON null for missing values. The 23 inputs are lags of 24, 25, 26, 30, 36, 48, 72 and 168 hours, followed by mean, sample standard deviation and count for 6, 24 and 168 hours ending at lag 24, then sine and cosine for hour, weekday and day of year. The included calendar table preserves the original values near tree thresholds across platforms. Compute features on a continuous hourly index and keep incomplete hours missing.

For a source-data replay, obtain the [UCI data ZIP](https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip) and save it as `household.zip`. The scorer checks its SHA-256. It compares 24 warm-up and 600 evaluation forecasts per block against the archived centers. MAE uses only observed evaluation hours. Calendar times follow the source with no time-zone conversion.

~~~sh
python infer_household.py weights --evaluate household.zip
python infer_household.py weights --block household_2010_summer --evaluate household.zip
~~~

The [v10 protocol](baseline/v10/twinresolve/REPRODUCE.md) describes how to replay the interval policies, starting with seed 45103. These two point forecasts are fixed inputs to that evaluation. Keep the later v15 interval comparison separate.

## Verification scope

Replaying the original UCI data reproduced all 1,248 archived forecast centers exactly, including warm-up. Winter MAE decreased from 0.674534 to 0.645638 kW with the original bias correction over 598 observed hours. Summer MAE decreased from 0.417694 to 0.400572 kW over 599 observed hours. These are point forecasts for two periods in a single household.
