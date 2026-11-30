# MarketForge-QTR-Energy v15 final handoff

Branch: v15/market. Scientific source commit: b75f9bf3ce90fdc5e2a3fd8799d6bcabefeb01d0.

Selected candidate: time_direct_h168.
Decision: KEEP v11_input. This is the once-only final result.

## Scope and validity

24 computational seeds conditional on two fixed households. External loss is kWh per next-hour observed increment; four availability paths share each target. Residential3/4 are newly introduced populations with household-specific past fitting. Final2017H1 is a temporal holdout, not zero-shot household prediction. Market and Twin share the same households.

Cumulative endpoints with publisher interpolation, missing values or resets are excluded. Original UTC clocks are retained. Only inputs are causally filled. Availability paths are imposed experiments; path-weighted feedback is a fixed four-view study.

The direct/residual HGB comparison uses identical features, fit rows, weights, 3 leaves and64 iterations. The full expert system is not capacity-equivalent to one HGB. The frozen v14 selected method and all strong original comparators remain.

## Primary paired comparisons

| Reference | Candidate mean | Reference mean | Difference |95% CI | Holm p | W/T/L |
|---|---:|---:|---:|---|---:|---|
| v11_input | 0.1797185270 | 0.1807497465 | -0.0010312195 | [-0.0013349211, -0.0007275179] | 3.7050692e-07 | 21/0/3 |
| residual_endpoint | 0.1797185270 | 0.1839249274 | -0.0042064004 | [-0.0049758568, -0.0034369440] | 1.4307364e-10 | 24/0/0 |

## Gates

- mean_improvement_vs_v11: True
- raw_endpoint_harm: True
- primary_holm: True
- domain_state_harm: False
- matched_direct_budget: True
- timing_and_information_contracts: True
- new_external_population: True
- source_and_data_lock: True

## All external method means

| Method | Native MAE, kWh |
|---|---:|
| direct_endpoint | 0.2196188479 |
| legacy_early | 0.1869217380 |
| legacy_full | 0.1867473247 |
| origin_direct | 0.1783533643 |
| residual_endpoint | 0.1839249274 |
| residual_global | 0.1800779722 |
| residual_recent_guard | 0.1800907023 |
| selected_policy | 0.1797185270 |
| time_direct_h168 | 0.1797185270 |
| time_direct_h24 | 0.1826940458 |
| time_residual_h168 | 0.1798357439 |
| v11_endpoint | 0.1850647323 |
| v11_input | 0.1807497465 |
| v14_selected | 0.1784571310 |

## Evidence and commands

Phase evidence: artifacts/v15/market/final/per_seed.csv, state_per_seed.csv, primary_comparisons.csv, paired_primary_rows.csv, harm_checks.csv, runtime_comparisons.csv and independent_verification.json. Each case retains forecasts, original targets/clocks, issued expert values/weights, maturity events, baseline capacity receipts and file hashes. ARTIFACT_MANIFEST.json covers every saved artifact and project source.

Reproduce in a separate copy, preserving delivered artifacts:

```text
python -B -m unittest discover -s v15/market -p "test_*.py" -v
python -B v15/market/run.py --phase development
python -B v15/market/run.py --phase selection
python -B v15/market/verify.py --phase development
python -B v15/market/verify.py --phase selection
python -B v15/market/run.py --seal
python -B v15/market/run.py --phase final --confirm-locked-final
python -B v15/market/verify.py --phase final
```

Final execution requires root readiness review and creates an exclusive receipt. Completed final experiments cannot be rerun. The verifier reconstructs saved predictions and paired statistics independently of the experiment runtime but writes derived audit files.

## Limitations

- two convenience households, not 24 independent households.
- development and selection share permitted2016H2 targets with disjoint seeds.
- counterfactual four-view availability experiment, not real provider outage history.
- matched HGB representation budget, not one-model total ensemble capacity.
- no new regret, coverage, risk certificate or operational savings claim.
- exact v13 replay remains NOT VERIFIED.
