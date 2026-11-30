# Empirical energy data

Source: Candanedo, L. (2017). Appliances Energy Prediction [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5VC8G

Canonical page: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

License: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/

The bundled `appliances_energy.csv` is the original unmodified `energydata_complete.csv`, renamed for a stable local path. `source_manifest.json` records download and CSV SHA-256 digests. The file contains 19,735 records for one low-energy house, sampled every 10 minutes from 2016-01-11 17:00:00 to 2016-05-27 18:00:00. The timestamps have no explicit timezone, and the experiments leave them naive. Appliances energy is recorded in Wh per 10-minute period.

The dataset has no source publication, ingestion or revision archive. Communication outages, delayed events and revised targets in the pilots are explicitly simulated. They are not evidence that the historical house had those outages or release patterns. The airport weather fields were interpolated from hourly observations; the pilots exclude these fields, random nuisance columns and all future measurements from forecast inputs. Sensor observations are assumed accessible after their recorded period, and inputs end strictly before the prediction origin.

This single-house dataset is not a five-domain energy corpus and does not establish transfer to unseen real households. DeviceGuard uses a separate synthetic population with disjoint household identities.
