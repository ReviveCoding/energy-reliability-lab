# PhysicalTwin-Audit v15

This project implements an observable, cost-sensitive decision tree for the
Gray4-to-Gray7 convex path. The executable algorithm uses development teacher
losses after the original independent audit. It never routes on mechanism or
operating-cell labels. Those labels appear only in saved evaluation tables.

## Decision and evidence status

Development and selection each used 12 registered new seeds. Both guarded trees
selected the exact Gray7 root leaf in both audit contracts. The registered
selection tie chose `safe_depth1`. It exactly matches v12 on all development and
selection rows. This is a truthful negative result for the 1% improvement target.
The new training procedure is implemented and tested, but its fitted deployable
policy reduces to the existing endpoint. It must not be advertised as an
accuracy improvement over Gray7.

The unguarded `point_depth2` diagnostic did learn splits and used weight 0.25 in
some regions. Its selection MAE changes against v12 were -0.128554% IID and
-0.462579% correlated. It was not eligible for selection or promotion. No
candidate, confidence guard or stability threshold was changed after selection.

The two saved final outcomes, when present, are reported in `FINAL_HANDOFF.md`
and `artifacts/v15/physical/FINAL_SUMMARY.json`. Do not infer a final result from
the development or selection tables.

## Method and boundaries

The three input features are observed mean temperature and the fitted Gray7
discharge and order coefficients. The only actions are path weights 0, 0.25,
0.5, 0.75 and 1. A small hard tree minimizes the actual post-audit continuous
validation MAE. A candidate shrinkage leaf needs at least eight development
seeds, at least two thirds seed wins and a negative one-sided 90% paired t upper
bound against Gray7. Twelve leave-one-seed trees provide the registered vote
and weight-span stability checks. Invalid features, distance beyond the fixed
development support radius, and instability return exact Gray7.

The tree and candidate coefficients are frozen before audit observations.
Independent audit data select only the deployment strength lambda. IID uses
108 target-fit pairs and 36 audit pairs; correlated uses 72 and 72. Each totals
144 pairs, or 288 physical rollouts. Separate offline simulator teacher data
are disclosed in the training receipt and are not represented as deployment
measurements.

The original 12-point Gaussian audit, alpha, degrees of freedom and practical
menu margin are unchanged. The statistical certificate concerns menu MSE
relative to frozen physics. It is not a continuous-domain MAE certificate or a
hardware safety result. The deterministic model constraints are documented in
`PHYSICAL_CONSTRAINTS.md`.

## Controls and inference

Each seed contains 2,640 performance rows: all three mechanisms, four operating
cells, five noise modes, and 21 IID or 23 correlated methods. These rows are
dependent observations within the seed. Primary inference averages internally
before comparing seeds, with n=24 in final and exactly two primary contrasts
against v12 Gray7. Holm-adjusted paired t and sign tests, pointwise 95% intervals,
and the original simultaneous practical 1% upper bound are retained.

All executable v12 controls remain, including frozen physics, unchecked target
fits at 36/72/108/144 pairs, family audit, weighted v12 and the original joint or
block audit controls. All four historical v14 routing variants use the frozen
v14 registry. No exact v13 cellwise source was available, so exact v13 replay
remains unverified. A renamed diagnostic must not be treated as that source.

The independent calibration uses 20,000 draws per noise mode, separate registered
calibration entropy, all five possible path weights and two harmful geometries.
The 30 required valid-contract comparisons retain the original 0.005 excess-harm
tolerance. Their maximum simultaneous upper bound is 0.0019151948005344875.
This finite geometric calibration does not establish a universal harm guarantee.

## Saved evidence and reproduction

`training/` contains 288 teacher records and per-seed arrays sufficient to
reconstruct all 1,440 path losses. Each evaluation phase saves coefficients,
predictions' feature matrices, responses, menu truth, model locks, purchases,
measurements, routes and certificates. `verify.py` imports no experiment,
learner or audit code and independently reconstructs the original losses,
deployments, routing, physical constraints, paired statistics and calibration.

These commands create evidence and belong only in a separate reproduction copy
with a new output directory. They must not overwrite the delivered evidence:

```bash
python3 -B start.py --check
python3 -B v15/physical/tests.py
python3 -B v15/physical/run.py --phase development
python3 -B v15/physical/run.py --phase selection
python3 -B v15/physical/run.py --phase calibration
python3 -B v15/physical/verify.py --phase development
python3 -B v15/physical/verify.py --phase selection
python3 -B v15/physical/run.py --phase lock
```

`run.py --phase validate-lock` is read only. The final command requires both the
locked protocol and root readiness acknowledgement. It writes an exclusive
start receipt and refuses a repeated final attempt. Do not run it again on a
completed delivery. To reproduce the final statistics without scientific
reruns, use `verify.py --phase final` in a separate reproduction copy because
that verifier writes derived reports.

The measured execution environment is Linux, Python 3.12.14, NumPy 2.3.5,
SciPy 1.17.0, pandas 2.2.3, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl
3.6.0, with the four registered numerical thread settings fixed to one.
No Windows experiment or hardware validation is claimed here.
