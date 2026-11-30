# MarketForge-QTR-Energy v14

This branch implements a baseline-anchored residual expert study above the immutable v12 pipeline. The v11 input policy remains the default unless every registered final promotion gate passes.

## Methods and preserved controls

The four experts are full legacy, v11 input, the small v12 residual HGB endpoint, and that endpoint with a bounded median correction from the latest 32 matured residual errors in each availability state. Six registered controllers compare exponential, fixed-share and state-pooled fixed-share updates with learning rates 0.02 and 0.10. Every issued mixture retains at least 20% full legacy. A nonfinite expert triggers the unchanged legacy forecast. The explicit zero-correction function and saved early legacy control preserve the zero action.

The saved comparison family retains full/early legacy, v11 input/endpoint, raw v12 residual, v12 global guard, v12 recent guard and direct-target HGB. The v12 guard is not described as an exact v13 replay. The original v13 source archive is unavailable.

Residual and direct HGB fits use identical feature matrices, rows, sample weights, 3 leaves and 64 iterations; their target representation is the intended difference. The full inherited upstream bank uses 51,200 updates. The ensemble combines existing expert models and adds no new HGB fit. Its complete upstream/model and online overhead are recorded separately; a matched single-HGB comparison does not imply equal deployed size for the entire ensemble.

## New external data contract

The official OPSD household_data archive dated 2020-04-15 is available at https://data.open-power-system-data.org/household_data/2020-04-15/ under CC-BY-4.0. Its publisher processing code forms the 60-minute table using the last cumulative reading in each hour. The adapter differences adjacent cumulative kWh readings. Both endpoints must be finite and not publisher-imputed, and negative increments are excluded. A bucket's measurement becomes available at bucket start plus one hour.

The source CSV digest is `15956440b27465686eae2abf5895cbc3dab80f934a891bcb2f4f944428e97d60`. Its raw file and publisher metadata remain outside the immutable historical baseline. Fixed UTC periods are 2016 training, 2017 validation, and 2018 held-out. Before inspecting values or predictive performance, the protocol required at least 1,000 eligible origins in each period and chose the first two eligible sites in residential1 through residential6 order. Only residential5 and residential6 qualified. The quality-only receipt is `external_eligibility.json`.

Every selected target remains an observed, unfilled next-hour kWh increment. A complete UTC grid is retained for input histories; causal input-only forward fill never compresses disjoint valid intervals into fictitious adjacent hours. Household inputs preserve 14 raw features, 16 network features and 19 HGB features, including five fixed auxiliary slots. Tetouan development uses its inherited 13/15/18 feature dimensions. Information is matched within each domain. The inherited three-output upstream network retains its primary standardized log1p energy target and two constant-zero auxiliary target slots on the OPSD track; no unregistered auxiliary supervised labels are added. This is an explicit new-domain adaptation, not a replay of the prior UCI household model.

These are two additional sites, not 16 independent household samples. The 16 paired final computational seeds are analyzed after averaging the two sites. Generalization to a household population is not established by seed uncertainty. TwinResolve-Interval may share the same external sites; those outcomes do not supply independent population replication. Availability paths are simulated, and the source is not an archival real-time publication feed.

## Files

- `methods.py`: maturity-checked aggregation and exact fallback actions.
- `external_adapter.py`: publisher-quality exclusions, hourly target units and calendar splits.
- `protocol.json`, `external_contract.json`: candidate, statistical and source contracts.
- `run.py`: full-budget development/selection, source sealing and single-use final runner.
- `verify.py`: independent reconstruction of all MAEs, seed contrasts, Holm correction, exact sign tests, practical and harm gates; no experiment runtime is imported.
- `test_*.py`: poisoning, timing, quality, scaling and lock tests.
- `selected_parameters.json` and `pre_final_lock.json`: created only after the corresponding completed stages.

Per-case artifacts include strong-baseline and candidate forecasts, per-seed and conditional-state MAEs, sampled/transition weight paths, complete maturity-update ledgers, post-transition recovery, matched-fit receipts and per-stage runtimes. Completed-case files are hashed. The final start receipt is created exclusively and a completed final execution cannot be rerun.

## Reproduction from this worktree

Use the pinned versions in `baseline/v12/requirements_v12.txt` and the locked Python version. All numerical libraries run with one thread. The coordinator can run independent seed phases in separate single-thread processes.

```bash
python3 -B start.py --check
python3 -B -m unittest discover -s v14/market -p 'test_*.py' -v
python3 -B v14/market/run.py --phase development
python3 -B v14/market/verify.py --phase development
python3 -B v14/market/run.py --phase selection
python3 -B v14/market/verify.py --phase selection
python3 -B v14/market/run.py --seal
```

Those stage commands require new output directories. An interrupted stage can use `--resume`, which checks complete-case source and artifact hashes before skipping them. A source change invalidates that resumption. Original development smoke outputs are preserved separately in `artifacts/v14/market/smoke_development`.

Only after the parent's readiness review, the sealed final command is:

```bash
python3 -B v14/market/run.py --phase final --confirm-locked-final --external-source ../external_opsd/household_data_60min_singleindex.csv
python3 -B v14/market/verify.py --phase final
```

The final command checks the source/selection/data/seed/dependency lock before opening the registered final experiment. A partial interrupted execution can resume under the identical lock; a completed one is refused. Final outcomes cannot alter the chosen controller, gates or family.
