# v15 peer review before final data access

Market's implementation owner independently read the Twin v15 core implementation before either project accessed final outcomes. The review checked:

- correct signs in the lower and upper interval-score decomposition;
- convexity of tail penalties along the interpolation path and the feasibility of shrinking the right endpoint of the admissible fraction interval;
- continuous hinge-breakpoint minimization on the long history plus the separate short-history gain and margin check;
- `issue + 24` maturity, finite-target-only updates, and use of original issued component endpoints;
- direct-preserving radial interval-crossing repair;
- pointwise tail monotonicity of outward corrections and the distinction between this property and empirical future-loss claims.

No specific blocker was found in this review. It does not replace automated contracts, source locks, independent raw-score reconstruction, or the final promotion gates.

Twin's owner separately reviewed Market's physical-time accumulation and clean cumulative-meter adapter. The two minor Market findings concerned a diagnostic issue-clock field name and inactive-expert numerical fallback; the Market owner corrected those before its experiment. No scientific result from one project was used to tune the other's final configuration.
