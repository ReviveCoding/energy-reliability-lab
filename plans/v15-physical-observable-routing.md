# PhysicalTwin-Audit v15 observable-routing plan

Date: 2026-11-30. This plan is written before v15 code and outcome generation.

## Problem and frozen baseline

v14 motivates a new hypothesis, not another v15 sample. Its soft router diluted
Gray7 even where development strata selected the exact Gray7 endpoint. The new
method will optimize an actual observable decision rule using the loss after
the independent audit, rather than optimizing latent strata and averaging their
weights at deployment. The default remains the executable v12 Gray7 singleton.
All baseline, evidence, v14 source, v14 parameters and prior artifact bytes are
immutable. Exact v13 replay remains unavailable and is never relabeled.

## Proposed algorithm and candidate set

Use the convex path weights [0, .25, .5, .75, 1]. Each weight gives one candidate
fixed before the original singleton audit; that audit chooses lambda only.
Development training records contain the same three observable features used
by v14: measured mean temperature and fitted Gray7 discharge/order coefficients.
No runtime or learner API receives latent mechanism, shift, noise labels, audit
responses or future test responses.

Fit small cost-sensitive decision trees directly to the audited continuous-MAE
loss table. A split and its leaf weights are scored by the actual losses of the
observations routed through that split. Thus deployment and training use the
same hard observable partition, with no later mixing between latent strata.
Candidate split points are the .2/.4/.6/.8 empirical feature quantiles. A child
must contain at least 16 records and eight distinct development seeds. Stop if
the actual routed loss reduction is no greater than 1e-12. Numerical ties favor
Gray7, then larger Gray7 weights, then simpler/earlier splits.

The two selectable policies are safe_depth1 and safe_depth2. In each leaf a
non-Gray7 weight is eligible only if at least eight distinct development seeds
support it, at least two thirds of the seed-mean differences favor it, and its
one-sided 90% t upper bound against Gray7 is below zero. These are fixed learner
regularizers, not a new deployment safety theorem or relaxed promotion gate.
Train twelve leave-one-development-seed trees as well. At runtime shrinkage
requires at least 75% of those trees to choose shrinkage and the full set of
their weights, together with the main tree weight, to span no more than .25.
Otherwise return the exact Gray7 endpoint. Invalid features or distance over 3
from every standardized development feature also return Gray7. Feature scales
retain floors [1, .001, .0001].

An unguarded point_depth2 tree is a diagnostic ablation only. The five fixed
weights are retained as diagnostic training/action controls. Every original
executable v12 arm is retained, including frozen physics, original four-model
joint/block6 audit, weighted audit, legacy joint/block3, target108/72 block3 and
unchecked target Gray7 with 36/72/108/144 fitting pairs. All four frozen v14
router variants are retained under v14-prefixed names using their original
selected registry; v14_safe is the named historical comparison.

## Information, training objective and samples

Use exactly config/v15_seed_registry.json: 12 development, 12 selection and 24
final seeds, plus separately registered debug and calibration seeds. The v15
entropy is new. Development teachers use 1024 independently generated validation
pairs per internal cell and eight independent simulated audit draws per primary
noise mode. Their targets are the post-audit deployed model's continuous MAE.
The same four-candidate audit allocation and fixed-menu audit equation are used
for every weight. Validation stream 39000, teacher audit streams 35000 onward,
evaluation audit streams 30000 onward, and evaluation test stream 40000 remain
distinct. These simulated teacher outcomes are disclosed offline research
supervision, not free deployment observations. Mechanism/shift metadata may be
stored for reporting, but are not inputs to tree fitting or routing.

Training uses only development teachers. Development readout uses independent
evaluation audit/test streams. Selection evaluates both locked safe candidates
on all 12 new selection seeds without refitting. Choose the configuration that
minimizes the worse of the two primary relative-MAE changes versus v12; ties
favor safe_depth1. Keep that choice even if neither configuration improves.
The diagnostic point tree and fixed-weight arms cannot be selected after seeing
their performance. Record all failures and all candidate results.

## Estimand, family and unchanged promotion gates

The independent unit is one seed after equal averaging of three mechanisms and
four operating cells. IID additionally averages nominal and 1.5-scale Gaussian
noise; correlated uses correlated Gaussian noise. Final n=24. The primary family
is exactly two contrasts: selected v15 policy versus v12 Gray7, one per contract.
Save paired values, differences, pointwise 95% t CI, two-sided paired t and exact
sign tests, Holm corrections, wins/ties/losses, and the one-sided family-adjusted
95% bound for candidate minus .99 times reference. Promotion still requires
at least 1% mean MAE improvement, the practical upper bound below zero, Holm
t p<.05, and every cost/information/physical/calibration condition. Failed gates
retain v12; diagnostic performance never creates another primary family.

## Cost, physics and calibration

Retain target108+audit36 for IID and target72+audit72 for correlated: exactly 144
pairs and 288 physical rollouts. Retain original 12-point counts, alpha .025,
df24/df5, singleton t critical values and conditional fixed-menu MSE estimand.
The target72 block3 diagnostic remains explicitly 108 total pairs. All convex
weights and lambda preserve the inherited affine coefficient polytope and exact
anchors; continuous-MAE or hardware statistical safety is not claimed.

Using the first separately registered calibration seed, run 20,000 independent
noise trials per original noise mode with the same beneficial, near-zero and
adversarial fixed templates as v14. Evaluate every allowed path weight and Gray7
on paired noise. The required family has 30 comparisons: five weights, two
near-zero/adversarial geometries, and the three primary contract/noise pairs.
The tolerance remains .005 excess harmful-adoption probability. Use the exact
Clopper-Pearson upper bound on positive paired discordances with Bonferroni
correction; retain negative discordances and all trial arrays. Shared geometries
and weights do not multiply the independent trial count. This finite-template
calibration is not a uniform empirical guarantee over physical systems.

## Tests and evidence

Test observable-only learner/runtime APIs; latent-label permutation invariance;
future/audit/test-response poisoning; complete-seed holdout; deterministic tree
training; direct loss-minimizing observable partitions; exact Gray7 fallback;
support, confidence and stability gates; convex path/anchor/increment constraints;
exact audit counts/critical values; unpurchased-observation poisoning; original
v12 and frozen-v14 equality; independent stream/seed separation; and exclusive
final receipt refusal. Use only registered debug seeds for smoke tests.

Save teacher losses, validation arrays and audit lambdas, full fitted trees and
leave-one-seed trees, route traces, per-seed/cell results, purchased-query ledgers,
pre-audit model/plan locks, deployed coefficients and continuous evaluation
arrays. Independent verification imports no experiment/model runtime. It
recomputes MAE/MSE from saved arrays, primary statistics, cost and confidence
ledgers, constraints, source/parameter hashes, calibration and every promotion
gate. Do not count repeated arms/noise modes/cells as independent seeds.

## Source/data/statistical lock and final

Lock this plan, v15 source/protocol/tests, exact dependencies and thread settings,
new registered seeds, original frozen inventory, a digest snapshot of all prior
source/evidence/artifacts present in this worktree, teacher data, training model,
selection choice, development/selection/calibration receipts and independent
verification. Send a concrete readiness handoff to root before final. Root review
is the operational checkpoint; user authorization for the once-only final is
already provided. Create the exclusive final-start receipt before any final
seed generation. Validate the same lock before and after that one execution.

## Files and final handoff

New source/docs: v15/physical. New results: artifacts/v15/physical. This plan:
plans/v15-physical-observable-routing.md. Do not edit shared docs/config or any
previous-version file. Complete handoff records source commit, commands,
preservation evidence, seed scope, all primary outcomes/failed gates, limitations
and a complete artifact manifest excluding itself. Existing artifacts are never
overwritten; reproduction requires a separate output copy. Root integrates
shared claims, delivery and Windows checks.
