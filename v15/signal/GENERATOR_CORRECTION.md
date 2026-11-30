# Pre-final generator correction

The inherited Signal generator initializes its historical law bank with `offset + seed + operator_index*100000 + historical_per_class` and its p0 bank with `offset + seed + operator_index*100000 + 910003`. The v15 numeric registry gap from development to selection is 100000. Consequently, corresponding development/operator1 and selection/operator0 banks can use the same scalar RNG seed. Full cases remain different, but disjoint registry identifiers alone do not establish independent generated information.

This issue was found by source review before a final lock or final generation. The original v12 and v14 source/results are unchanged. Initial v15 development and selection files are retained under `artifacts/v15/signal/initial_arithmetic_rng_diagnostic/`. They are not used in the corrected model, configuration selection or final analysis and do not add independent samples.

The v15 generation harness adds a fixed namespace to the inherited offset: development 1000000000000, selection 2000000000000, final 3000000000000, debug 9000000000000. Registered external seed identities remain unchanged so the independent unit is still a seed. A contract test enumerates all derived law, p0, current-label and event stream integers across registered phases and rejects any phase overlap. Final generation remains once-only after the corrected development and selection model and source lock.

This validity correction does not change algorithms, candidate set, selection rule, practical thresholds or statistical families. Both initial and corrected records are delivered to make the change reviewable.
