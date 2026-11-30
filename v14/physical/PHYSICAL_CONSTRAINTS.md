# Continuous physical constraints of the convex path

This argument applies to the inherited simulated battery basis and the declared input box. It is a deterministic model constraint result. It does not turn the statistical audit into a population MAE or hardware safety certificate.

## Coefficient polytope

The unchanged basis is defined in `baseline/v5/physical/core.py`, functions `basis` and `vertex_constraints`. Gray4 embeds four fitted coefficients in the same seven-dimensional space as Gray7. Write those vectors as theta4 and theta7. Both constrained learners satisfy the same 16 vertex inequalities:

```
lower <= A theta <= upper
```

For every weight w between zero and one, the new coefficients are:

```
theta(w) = (1-w) theta4 + w theta7
```

Linearity gives `A theta(w) = (1-w) A theta4 + w A theta7`. Each lower and upper inequality therefore holds for every w, including values between the 11 weights used in the numerical contract test. The final audit chooses lambda between zero and one to mix the fixed candidate with the feasible frozen-physics coefficient vector. The same argument applies a second time to this deployed model.

## Why the vertex inequalities cover the continuous box

Let T be normalized temperature `(temperature-20)/10`, S be centered initial state of charge `s0-.5`, C be cumulative charge, and D be cumulative discharge. The correction basis is `[D, C*T, D*T, area, C*S, D*S, C*D/10]`. With at most one of charging and discharging active in a time step, incremental charge efficiency is affine in T, S, and prior D. Incremental reciprocal discharge efficiency is affine in T, S, and prior C. Their coefficient rows are exactly those returned by `vertex_constraints`.

An affine function on a rectangular box attains its extremes at vertices. Eight charge vertices and eight discharge vertices therefore establish the efficiency bounds throughout the continuous box: temperature 8 to 43, initial state of charge 0.15 to 0.85, cumulative charge/discharge 0 to 18, and power magnitude at most 3. The allowed charge efficiency and discharge efficiency are 0.80 to 0.98. The runner checks the box before fitting, validation and evaluation.

The inherited control generator in `baseline/v4/physical/reference_v1.py` constructs each next control using conservative state envelopes for these same efficiency limits. These envelopes stay between 1 and 9. The efficiency bounds consequently preserve the operating envelope for every generated trajectory, not just its final state. The contract tests regenerate all development/selection input banks, including shifted banks, and verify their input boxes and conservative state envelopes. No final outcomes are used by this check.

## Exact anchors

The three inherited anchors have initial state of charge 0.5, temperature 20, and constant positive charge controls. At these anchors, D, T, S and the order-area term are all zero. Every coordinate of the correction basis is therefore zero at every step. This is true for both endpoint models, every path weight, and every deployment strength. It proves exact preservation of the complete anchor trajectories independently of numerical fitting tolerance.

## Executable evidence

`tests.py` checks every vertex inequality at 11 path weights, exact anchor corrections, continuous trajectory increment constraints, exact Gray7 fallback, and equivalence of the fast response evaluator to the inherited evaluator. The independent artifact verifier checks coefficient-constraint slack and anchor metrics for every saved deployed model. Pre-audit model locks retain the coefficients so these checks are reviewable.

The Gaussian statistical certificate remains conditional on the fixed 12-point menu. Its target is menu-weighted MSE relative to frozen physics. Continuous test MAE, state envelopes and hardware behavior are separate quantities.
