# v13 targeted experiment execution notes

- Device and Signal completed all expensive simulations before their first summary pass hit a duplicate-key reporting error. The raw outputs were preserved and summaries were regenerated without changing policies or predictions.
- Device emitted a non-finite sentinel subtraction warning for ineligible states. The implementation was changed to compute uncertainty only on finite entries; a first-seed replay matched the saved outputs to 1.42e-14 with no nonnumeric mismatch.
- Twin final initially referenced an obsolete metadata key after the asymmetric-pair change. Only the execution-path metadata lookup was corrected; selected parameters and scientific policy were unchanged.
- The inherited Twin v12 contract test imported the replaced common-strength gate. The original failure and source are preserved under twinresolve/initial_failures, and the test was updated to exercise the pair gate; all 12 checks passed.
- Four inherited optimizer status failures occurred only in v11_global002 comparator rows for two Twin seeds. The new asymmetric pair methods completed and all 16 final seeds produced complete outputs.
