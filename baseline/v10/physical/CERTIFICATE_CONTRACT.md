# PhysicalTwin v10 certificate contract

## Preserved problem

Candidates and the frozen physics reference are fitted before independent audit
responses. For fixed menu weights w and correction direction d_k, define

\[
B_k=\sum_i w_i d_{ik}^2,\qquad
g_k=\sum_i w_i d_{ik}(\mu_i-r_i).
\]

Every allowed correction is r+lambda d_k with 0<=lambda<=1. Its menu MSE
difference is B_k lambda^2-2g_k lambda. If L_k<=g_k for all candidates then
B_k lambda^2-2L_k lambda simultaneously upper-bounds all candidate/strength
choices. Audit-based selection of a candidate and strength needs no additional
multiplicity beyond the simultaneous moment event. The practical improvement
margin remains 0.00001 kWh squared. Convex deployment preserves the existing
gray-box constraints and original anchor values.

## Unknown common Gaussian scale

Observe Y_ij=mu_i+epsilon_ij at the fixed input points. Counts n_i are fixed
before outcomes, total N=36, menu m=12, and each n_i>=2. Under independent
epsilon_ij~N(0,sigma squared), the pooled within-point variance is

\[
S^2=\frac{\sum_i\sum_j(Y_{ij}-\bar Y_i)^2}{N-m},\qquad\nu=N-m=24.
\]

Then nu S squared/sigma squared is chi-square with nu degrees of freedom and
independent of every point mean. The moment covariance is sigma squared times
C, where C_kl=sum_i w_i squared d_ik d_il/n_i. Consequently the vector
(g_hat_k-g_k)/(S sqrt(C_kk)) has a multivariate t law with common chi-square
denominator, known correlation from fixed geometry, and nu degrees of freedom.

The joint-t critical value uses 65,536 independent Gaussian/chi-square draws.
The order statistic uses the same binomial probability-tolerance construction
as v9, charging statistical alpha 0.0249 and numerical failure 0.0001 to total
0.025. This statement conditions on fixed fits/menu/counts, but averages over
both audit randomness and independent numerical critical-value randomness.
It is not a claim conditional on an observed variance estimate or on one
realized Monte Carlo critical value.

The Bonferroni-t arm uses t_(1-alpha/K,nu) with the same counts, responses,
candidate bank and estimated variance. A naive plug-in Gaussian arm deliberately
omits variance-estimation uncertainty and is a diagnostic, not a certificate.
When sigma is actually known, the frozen known-Gaussian arm remains available.

## Arbitrary within-replication Gaussian covariance

Use balanced 12-point by 3-repeat observations, also costing exactly36pairs.
Each replication column Y_r is an independent draw from N(mu,Sigma), with
unknown Sigma that may be heteroscedastic and correlated across menu points.
For each fixed candidate k form one scalar contrast per replication:

\[
G_{kr}=\sum_i w_i d_{ik}(Y_{ir}-r_i).
\]

The three G_kr values are iid Gaussian for each k. The lower bound
mean(G_k)-t_(1-alpha/K,2) sd(G_k)/sqrt(3) is exact for that moment. Bonferroni
over K moments supplies the shared event regardless of correlation between
candidates. Only independence between replication vectors is required; point
independence within one replication is not. The low replication count makes
this arm conservative. It is a separate observation contract, not an
automatic noise-mode selector and not a universal time-series method.

## Verification and limits

The one-candidate t critical value is checked against SciPy. Replicate-contrast
lower bounds are independently checked against scipy.stats.ttest_1samp.
Unused/unpurchased responses, simulator noise mode and truth are excluded from
deployable decisions. Candidate fits never use audit outcomes. A fixed geometry
receives20,000 independent noise replications per prespecified noise condition
to check calibration; these are distinct from the16 performance seeds and
must not be pooled as additional performance observations.

The heavy-tail stress is outside both exact Gaussian contracts. Heteroscedastic
or correlated noise is outside the pooled joint-t contract. The measurements
are simulated paired residual responses, not actual battery observations.
Finite-menu MSE protection does not certify continuous-domain MAE or dominance
over a stronger fitted baseline. No actual-cost or hardware safety claim is
derived from the simulated pair ledger.

## Primary sources

- Charles W. Dunnett (1955), A Multiple Comparison Procedure for Comparing
  Several Treatments with a Control. DOI10.1080/01621459.1955.10501294.
  https://doi.org/10.1080/01621459.1955.10501294
- Hothorn et al., Simultaneous Inference Using Multiple Marginal Models.
  https://onlinelibrary.wiley.com/doi/full/10.1002/pst.2428
- NIST Engineering Statistics Handbook, Confidence Limits for the Mean.
  https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm

Studentization, multivariate-t inference and Bonferroni are established
methods. The v10 contribution is their explicit budgeted implementation for
the frozen correction-segment contract, separation of noise assumptions, and
independent calibration/accuracy/cost evaluation.

## Independent review before final results

A separate project reviewer checked the pooled chi-square independence for
unequal counts, common-denominator multivariate-t simulation, block contrast
Bonferroni construction, and the all-lambda nonnegative-segment extension.
No blocking mathematical issue was found. The review reiterated fixed
pre-audit candidates/allocation, independent replication blocks, and charging
the numerical critical-value failure probability.
