# DeviceGuard-Sense v14

This implementation adds paid Bayesian monitor-to-policy value to the frozen v12 sensor-acquisition experiment. It estimates gate-crossing probability and conditional future gain separately. Point, posterior-lower, and supported-safe policies share the original information boundary, source screen, update model, audit cost, and deployment budget. The safe policy exactly reproduces the bundled v12 policy while posterior support is unavailable.

## Execution

Run from the repository root using Python with `baseline/v12/requirements_v12.txt` versions:

```bash
python3 -B v14/device/test_contracts.py
python3 -B v14/device/run.py development
python3 -B v14/device/verify_reference.py
python3 -B v14/device/verify.py development
python3 -B v14/device/run.py selection
python3 -B v14/device/verify.py selection
python3 -B v14/device/run.py lock
```

Only after independent readiness review:

```bash
python3 -B v14/device/run.py final --confirm-locked-final
python3 -B v14/device/verify.py final
```

An existing completed run cannot be overwritten. `--resume` can continue unchanged sources and parameters from fully hashed completed seed checkpoints; it cannot repeat an incomplete seed checkpoint automatically. Final execution checks the source, dependency, selected-parameter, and seed-registry lock before touching final seeds.

## Experimental scope

The primary slice uses all five original conditions, heterogeneous response, budget 0.5, and price 0.02. Homogeneous and literal-null responses are also executed as diagnostics. Every seed retains the original 384 fitting households, 32 fixed audit households, and 36,864 deployment decision cases. The independent unit is a seed, never a household-state row or a repeated query. Eight development and eight selection seeds precede the 16 final seeds.

The exact v12 callable is the required reference. `boundary_reimplementation` is an independently defined diagnostic inspired by the v13 report; the missing v13 source prevents an exact v13 replay claim. `future_information_oracle` deliberately receives future payloads only in evaluation and cannot be deployed or selected.

## Diagnostics and provenance

Results and receipts are under `artifacts/v14/device/`. Each seed saves metrics, audit receipts, paid monitor queries, updates, value decompositions, and decision traces. The decision-point counterfactual J gain compares different actions with the same current information and reservation state; it is a diagnostic, not a complete alternative trajectory or causal deployment savings estimate. State-specific MSE, monitor utilization, unpaid-query overlap, unique-label cost, pending labels, and launch waiting clocks are retained.

The inherited deferrable-batch objective excludes launch opportunity cost. This experiment reports waiting clocks without inserting a new cost term. The posterior bounds are working-model decision heuristics, not risk or coverage certificates. All data are simulated, and no operational energy savings or end-to-end privacy claim is supported.
