# DeviceGuard v11 reproduction

Keep the restored energy_method_lab/v1 through v10 directory layout unchanged.
Python imports those source files read-only. No GPU is required or used.
All scientific functions set BLAS/OMP/MKL/NUMEXPR to one thread and disable pyc.

From energy_method_lab/v11/deviceguard:

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python -m unittest test_methods.py -v
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python run.py --mode replay --seed 81103 --output user_replay_first
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 python verify_results.py user_replay_first
```

Output directories must not exist. Never overwrite original final results.
Full final reproduction uses --mode final --output user_replay_all and all16
protocol seeds. The code/protocol hashes must equal PROTOCOL_LOCK.json.
Do not run select_development.py or select_candidate.py again in the frozen
delivered directory: those are preserved development procedures that edit protocol.

The initial zero-prior source snapshot and debug/development outputs are retained.
Household-heldout development selected source_score prior and the recorded ridge.
Separate selection seeds selected one candidate before final16 seeds. The current
protocol is the locked final protocol; it is not the original development config.
RUN_START.json in each historical output records the actual hashes used then.

Replaying a saved seed checks deterministic implementation, not external validity
or a new statistical repetition. The independent unit is the RNG seed. Conditions,
states, time steps, audit queries, policies, and repeated replay are not extra n.

Dependencies: Python, NumPy, pandas, SciPy. Imported frozen source hashes are in
PROTOCOL_LOCK.json and the root RESTORED_BASELINE_SHA256.json. All new audit and
monitoring costs are charged once; historical training acquisition cost and initial
launch waiting opportunity cost are excluded as explicitly documented in report.
