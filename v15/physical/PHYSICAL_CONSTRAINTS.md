# Continuous physical constraints for v15

The unchanged battery basis and vertex constraints are defined in
`baseline/v5/physical/core.py`. The full continuous-box argument remains the
one in `v14/physical/PHYSICAL_CONSTRAINTS.md`. This v15 implementation changes
how a feasible path coefficient is chosen, not that basis or its constraints.

Let theta4 and theta7 be the seven-dimensional constrained coefficients, with
Gray4 embedded in the same space. Both satisfy lower <= A theta <= upper for
the same 16 charge/discharge vertex inequalities. For every w in [0,1],
theta(w) = (1-w) theta4 + w theta7 satisfies them by linearity. A hard tree
chooses one w using only pre-audit data. No averaging over latent operating
labels is required. The final lambda in [0,1] mixes theta(w) with feasible
frozen physics, so the same convexity proof applies to the deployed model.

Incremental charge efficiency is affine in normalized temperature, centered
initial state of charge and prior cumulative discharge. Reciprocal discharge
efficiency is affine in temperature, state of charge and prior cumulative
charge. An affine function reaches its extrema at box vertices. The eight
charge and eight discharge inequalities therefore cover the entire declared
box: temperature 8 to 43, initial state of charge 0.15 to 0.85, cumulative charge
and discharge at most 18, and power magnitude at most 3. The efficiency limits
are 0.80 and 0.98. The unchanged conservative trajectory generator enforces the
corresponding state envelope between 1 and 9.

At the inherited three anchors, all seven correction-basis terms vanish at
every time step. This proves exact anchor preservation for every path weight
and every final deployment strength, independently of numerical fit error.

The v15 contract test evaluates 21 weights, all vertex inequalities, actual
trajectory increments, exact anchors and the exact Gray7 endpoint. Saved
evaluation arrays retain the feature matrices and every deployed coefficient.
The independent verifier constructs the 16 inequalities separately and checks
all deployed coefficients as well as reconstructing MAE and MSE from those
arrays. This establishes constraints of the declared simulator model; it does
not change the conditional fixed-menu scope of the statistical audit.
