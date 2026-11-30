# v14 Research Plan

## Shared objective

Change the selection layer that caused v13 failures without increasing free parameters merely by adding thresholds or finer candidate grids. Preserve v12 defaults unless all project-specific promotion gates pass.

## A. DeviceGuard-Sense: Bayesian Monitor-to-Policy Value

### Baseline

`v12 anchor-monitor-horizon`.

### v13 failure to solve

Boundary monitoring reduced monitor queries but increased deployment purchases and worsened after-shift J.

### Proposed method

Maintain a posterior over state-specific net acquisition gain:

\[
g_{s,t}=g_{s,t-1}+\epsilon_{s,t}
\]

Matured paired outcomes provide noisy observations of net gain after query cost. Estimate monitor value as:

\[
V_m(s)=P(\text{gate flip}\mid s)\,E[\Delta J_{future}\mid\text{flip},s]-C_m.
\]

Actions are `keep`, `suspend`, `monitor`, and `revalidate`. A safe wrapper only allows the new policy to leave the v12 action at sufficiently supported decision points.

### Minimal variants

1. v12 horizon
2. v13 boundary
3. MPV point estimate
4. MPV posterior lower bound
5. MPV lower bound plus v12 fallback
6. Future-information oracle, diagnostic only

### Required diagnostics

Gate-flip rate, J saved after a flip, monitor utilization, matured-before-last-decision rate, after-shift deployment purchases, state-specific MSE, no-query harm.

## B. MarketForge-QTR-Energy: Baseline-Anchored Residual Hedge

### Baselines

`v11_input`, `legacy_full`, and the raw residual HGB endpoint.

### v13 failure to solve

Both recent and global guards reduced the gain of a strong residual endpoint.

### Proposed method

Use a small expert set:

- legacy baseline
- stable residual endpoint
- stable residual plus a low-dimensional recent correction

Update expert weights after native-MAE feedback using fixed-share exponential weighting. Partially pool availability-state weights toward a global weight. Keep a baseline prior and fallback.

### External evidence requirement

The primary promotion evaluation must use a new household, site, or locked future period not used in v11-v13 selection. If such data are unavailable, mark external promotion NOT VERIFIED and run only a development experiment.

### Required diagnostics

Per-domain residual gain, state weight paths, baseline weight floor, transition recovery time, runtime, matched direct-HGB comparison, raw endpoint comparison.

## C. SignalForge-QX-Acquire: Candidate-Aware Finite-Horizon VOI Planner

### Baselines

v12 complete-plan policy, fixed-certified 512, fixed-supervised 512, and no-acquisition/baseline service.

### v13 failure to solve

Certificate distance alone did not distinguish useful additional labels from unnecessary acquisition.

### Proposed method

Use a belief state containing label count, horizon, delay, price, world belief, candidate type, empirical risk, and certificate upper. Distinguish candidate-specific label roles:

- fixed candidate: certification/selection value
- trainable candidate: fitting/certification/selection value
- baseline: no fitting value

Actions are stop and the locked batch options. Estimate finite-horizon Bellman values with model-based Monte Carlo or fitted value iteration. Compare expected-cost and robust/CVaR planners. A decision-point wrapper falls back to v12 where support or improvement evidence is insufficient.

### Required diagnostics

Wrong early-stop rate, excess acquisition rate, terminal risk, label cost, waiting loss, number of response batches, candidate-specific evidence growth, support coverage.

## D. PhysicalTwin-Audit: Hierarchical Complexity-Path Audit

### Baseline

v12 fixed full-target Gray7 singleton under the IID and correlated Gaussian audit contracts.

### v13 failure to solve

Independent cellwise hard selection nearly improved IID MAE by 1% but produced high selection variance and correlated-cell failures.

### Proposed method

Create a convex Gray4-Gray7 complexity path:

\[
f_{w,c}=(1-w_c)f_{Gray4,c}+w_cf_{Gray7,c}.
\]

Estimate cell weights with hierarchical partial pooling across mechanism and shift. Lock all weights before audit. Apply a stability fallback to Gray7 when leave-one-development-seed selection is unstable. Then run the same independent singleton audit and select only deployment strength \(\lambda\).

### Required checks

Convex preservation of every anchor and efficiency constraint, development-selection stability, audit independence, fixed 144-pair cost, near-zero/adversarial harmful-adoption simulation, continuous-domain harm.

## E. TwinResolve-Interval: Direct-Anchored Delayed Expert Aggregation

### Baseline

`latent_direct`.

### v13 failure to solve

Hard-selecting asymmetric lower/upper correction increased external interval score for all 16 seeds.

### Proposed method

Maintain a small fixed expert set:

- latent direct
- v12 common correction
- lower-only correction
- upper-only correction
- optional preregistered skew-aware expert

Aggregate valid endpoints with delayed exponential weights and fixed share. Use direct-heavy initial weights and a minimum direct weight. Update only when each issued interval's score matures. Use a robust/clipped update loss but evaluate the original interval score.

### Required diagnostics

Expert weight paths, first-120 and later score, lower/upper penalty, width, coverage, correction activity, direct recovery time, original-score versus clipped-update sensitivity.
