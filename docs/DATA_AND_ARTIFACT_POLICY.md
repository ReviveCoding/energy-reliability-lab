# Data and artifact policy

## Git tracked

- source code and tests
- protocol, plans, decisions, seed registry
- small summary tables
- reports and claims ledger
- environment lock and manifests

## Git ignored

- raw datasets
- model checkpoints
- `.npz`, `.joblib`, `.pt`, and large compressed arrays
- full per-step traces
- virtual environments and caches
- regenerated experiment result directories

## Artifact rule

Every final run must create a manifest containing:

- relative path
- file size
- SHA256
- project, version, seed scope, and role
- source commit
- environment hash
- command and timestamp

Prior-version evidence is immutable. New results go under a new versioned artifact directory.
