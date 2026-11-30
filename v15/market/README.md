# MarketForge-QTR-Energy v15

This experiment adds the already matched direct HGB to a small frozen expert bank and measures adaptation in physical hours. The two fixed candidates use 24-hour and 168-hour discounted-loss half-lives, eta 0.1 per normalized loss-hour and 24-hour recent residual memory. Strong original baselines, the frozen v14 selected method and two nonselectable ablations remain in all comparisons.

Read `plans/v15-market-time-aware-direct.md` and `protocol.json` for the scientific contract. New evidence lives only in `artifacts/v15/market/`. The research default remains v11 input unless all original promotion gates pass. No prior source or artifact is altered.

## Data scope

The shared quality-only contract introduces OPSD residential3 and residential4. Training and fitting use past2016 data; permitted development/selection evaluation uses2016H2 and final evaluation uses2017H1. The final period is a temporal holdout after household-specific fitting, not zero-shot prediction on unseen households. Market and Twin share these two populations. Computational seed n is separate from household count. Numeric development reads stop before2017. Imputed, missing or reset cumulative endpoints are excluded from targets. Availability paths are imposed experiments rather than actual publisher outages.

## Commands

Run from the repository root with Python3.12.14 and `baseline/v12/requirements_v12.txt` versions. All entry points force one numerical thread and avoid bytecode writes.

```text
python -B -m unittest discover -s v15/market -p "test_*.py" -v
python -B v15/market/run.py --phase debug
python -B v15/market/run.py --phase development
python -B v15/market/run.py --phase selection
python -B v15/market/verify.py --phase development
python -B v15/market/verify.py --phase selection
python -B v15/market/run.py --seal
```

After root readiness review, the once-only final command is:

```text
python -B v15/market/run.py --phase final --confirm-locked-final
python -B v15/market/verify.py --phase final
```

The verifier does not import experiment or baseline runtimes, but writes derived audits in the chosen v15 phase directory. Preserve delivered raw artifacts; use a separate reproduction copy when rerunning a completed research bundle. A completed final run is refused. Interrupted final execution can resume only against the same lock and verified case hashes.

## Interpretation

External primary loss is native kWh MAE with four availability paths sharing the same target. Tetouan diagnostics have different source units and are excluded from v15 parameter selection and primary tests. HGB direct/residual capacity is matched within each domain; the total expert ensemble is not a single-model capacity match. Runtime is scoped research timing, not evidence of deployed latency, monetary savings or energy savings. This method carries no new regret, coverage or risk-control guarantee.
