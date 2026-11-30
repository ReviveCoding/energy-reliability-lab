# SignalForge-QX-Acquire v14: candidate-aware finite-horizon value of information

## Problem and estimand

The v13 certificate-distance reserve did not change the v12 policy. The proposed controller uses a finite empirical transition model of candidate fitting, certification, and selection value. The estimand remains seed-level mean episode objective J, with the original ten operator/world cells equally weighted, 1024-step horizon, price 0.1, and delays 0, 24, 96. No claim of global planning optimality is made.

## Locked baseline and preserved files

Use the actual bundled v12 complete-plan controller and its frozen model files. Retain fixed-certified 512, fixed-supervised 512, no-query, and all eight inherited v12 comparison/service/latency ablation arms. All baseline/, evidence/, original locks, inputs, and results stay byte-identical. The eight original forecasting/certificate candidates and allocation across five looks remain unchanged. Paid looks are only 0, 32, 128, 512.

## Algorithm and candidate set

Build an empirical world-belief model from historical development training cases plus the eight registered v14 development seeds. A world is a training trajectory, not a scenario identifier exposed to the controller. Whitelisted candidate-specific empirical ranks, certificate upper bounds, audit fractions, fitting dependence, and forecast state define nearest-neighbor posterior weights. Candidate true risks may be offline training responses but never runtime inputs.

Use 32 nearest training trajectories with deterministic Gaussian distance weights. The empirical transition model supplies separate already-certified selection, newly-enabled certification, and same-candidate fitting gains. The first two split information value by the candidate's current certification status; this operational attribution is not a unique causal decomposition. Fixed candidates have zero fitting gain. Aggregate transitions with a finite Bellman rollout: initial stop, terminal jump128, terminal jump512, or probe32 followed by a terminal stop/jump128/jump512 decision. This is the original two-stage complete-plan action topology and permits direct batches without fictitious intermediate service.

Compare expected-cost and upper-tail CVaR (alpha 0.8) rollout values, and a selected safe wrapper. A separate predicted-value support check requires eight distinct training seeds and a distance limit calibrated only on registered development observations. At an unsupported initial point use the complete v12 policy exactly. At an unsupported post-probe point use the original v12 inner decision and continuation. The safe wrapper also requires predicted improvement against that same v12 continuation; it never forces deployment of an uncertified forecast.

The current certified snapshot is served during every batch delay. Final snapshot selection is entirely the original risk-certification implementation. Preserve the certificate/fitting split for every candidate.

## Information at decision time

The controller receives only the baseline PrefixProvider observable whitelist. Its inputs include current label count, remaining horizon, elapsed time, delay, price, selected candidate, candidate role, audit evidence, and the belief derived from current observations. It cannot see scenario/operator labels, latent true risks, unrequested prefixes, future observations, or the full simulation case. Evaluation and offline model fitting are separate functions.

## Files and artifacts

New source, tests, protocol, verification, and handoff belong to v14/signal/. Experiment artifacts belong to artifacts/v14/signal/. New source must not mutate inherited files or import-time output paths. Every generation saves cases, audit records, raw seed-level metrics, trace diagnostics, source hashes, seed split, and command metadata.

## Development and selection

Use development [16200103,16200240,16200377,16200514,16200651,16200788,16200925,16201062] and selection [16300103,16300240,16300377,16300514,16300651,16300788,16300925,16301062]. Historical training cases are explicitly labeled reused development data. Candidate parameters are fixed above; selection chooses expected versus CVaR per delay by mean selection J, ties favor CVaR. Enable the safe wrapper only if selection mean J improves over v12 and no operator/world cell has mean harm above 0.02. Otherwise retain v12 for that delay. No settings will be changed from final results.

## Final lock and comparison family

Seal final seeds from config/v14_seed_registry.json until code, tests, model, selection, protocol, dependency versions, and baseline hashes are locked. Save a create-once final-start receipt before any final generation. The final includes 16 independent seed replicates, ten cells per seed, and all three delays. Primary families contain the selected safe policy versus v12, fixed-certified, and fixed-supervised, separately at each delay (Holm3). No-query and expected/CVaR ablations are retained diagnostics. Save two-sided paired t tests, exact sign tests, Holm corrections, pointwise CIs, wins/ties/losses, and absolute practical margins.

## Promotion gates

Global replacement requires J improvement at least 0.01 versus v12 at delays 0 and 96, Holm-adjusted p below 0.05, no prespecified scenario/operator mean harm above 0.02, lower wrong-early-stop rate in weak prior shift, no erasing benefit from excess acquisition in stable/full-law cells, and verified fit/audit independence. Keep v12 if any gate fails. Delay-only adoption remains explicitly conditional.

## Diagnostics, tests, and independent verification

Report terminal risk, episode risk, label cost, waiting loss, response batches, wrong early stops, excess acquisition, candidate roles/gains, posterior support and fallback coverage. Wrong early stop is defined before evaluation as stopping below 512 without adoption when the original certified 512 action has positive realized total-objective gain; it is evaluation-only. Excess acquisition means paid labels with no positive realized objective gain versus stopping at zero. These diagnostics never enter runtime decisions.

Tests must poison privileged risk/scenario fields, unrequested prefixes, and future observations; verify exact baseline fallback, monotone paid-prefix access, candidate-specific fitting and audit independence, service timing, certificate immutability, finite beliefs and cost reconciliation. Recompute primary contrasts in a separate analysis module that does not import the controller. Verify every frozen historical digest again after completion.

## Rollback and limits

Keep all baseline defaults unless the registered gates pass. Evidence is conditional synthetic evaluation in the inherited finite outcome family, not real-service savings or a risk/coverage theorem. v13 source replay remains pending original source and is unnecessary for the declared v14 primary comparison against executable v12.
