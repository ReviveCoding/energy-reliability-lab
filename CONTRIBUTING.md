# Contributing

## Scope

Changes should preserve the distinction between scientific methods, experiment configuration, results, and publication documentation. A documentation or packaging update must not silently alter model behavior or a frozen experimental conclusion.

Read the [experiment contract](docs/EXPERIMENT_CONTRACT.md), [project lineage](docs/PROJECT_LINEAGE.md), and the relevant project plan before changing a method.

## Code and documentation changes

1. Work on a separate branch and keep changes focused on a stated problem.
2. Preserve canonical project names and the strong reference methods used by each evaluation.
3. Use the pinned dependencies in `requirements.txt` for scientific checks.
4. Run `python -B scripts/verify_release.py` and `python -B scripts/ci.py --output ../energy-ci-results` from the repository root. Use a new output path outside the checkout. Intentional changes to distributed files require an updated release manifest before the final integrity check.
5. Describe the problem, resulting behavior, validation performed, and any change in the evidence needed to reproduce a result.

Do not add generated caches, virtual environments, credentials, local machine configuration, or unreviewed large data files to Git. Dataset licenses and attribution remain attached to redistributed data and derived artifacts.

## Scientific changes

Before a new experiment, specify the information available at each decision time, data partitions, independent statistical unit, candidate set, baselines, observation budget, metrics, comparison families, practical-effect threshold, and acceptance rule. Register distinct development, selection, final, debugging, and calibration seeds.

Develop and select on the permitted development data. Fix the source, protocol, selected parameters, environment, and input digests before final evaluation. Final data must not be used to revise candidate selection or acceptance thresholds. If a method does not meet its declared criteria, retain the previous default and preserve the result.

Information-acquisition methods must account for paid queries, labels, waiting, monitoring, duplicates, and unused purchases. Delayed methods must test issue, release, maturity, and update order. Physical methods must retain declared constraints, observation allocation, and the independent audit contract.

Preserve future-label and unpurchased-value perturbation checks. A repeated implementation check is a replay, not an additional statistical sample. Conditions and time steps within a seed must not inflate the sample count.

## Results and corrections

Write new experiments into a new versioned output area. Never overwrite original final rows, model locks, decisions, or comparison tables. A correction should identify the original record, its replacement or clarification, the reason, and its effect on conclusions.

Report candidate and comparator values, paired differences, confidence intervals, unadjusted and adjusted tests, wins/ties/losses, practical-effect requirements, and the acceptance decision. State whether the data are synthetic, real targets with simulated release timing, reused targets, or held-out temporal data.

Use the same scope for a claim and its supporting evidence. Passing contract tests does not establish forecasting superiority, nominal coverage, hardware safety, production performance, or population-level generalization.

## Releases

Release preparation includes documentation review, link checks, dependency and contract checks, compact-result recomputation, and file-integrity verification. Release notes identify the research checkpoint, source distribution, compact evidence, and separately required archives.

The release manifest describes publication files. Historical experiment hashes describe original frozen inputs. Do not substitute publication hashes into historical experiment records or present a source-only check as a complete raw-evidence audit.
