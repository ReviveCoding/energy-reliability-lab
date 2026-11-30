# Documentation correction: Market final verification command

Date: 2026-11-30.

File: `v14/market/FINAL_HANDOFF.md`. This correction changes only the description preceding the existing reconstruction commands.

## Original wording

Read-only reconstruction and baseline verification remain available:

## Revised wording

Run independent reconstruction and baseline verification in a separate reproduction copy. The project verifier rewrites its derived audit tables:

## Reason and scope

`verify.py --phase final` reads saved experimental outputs but writes derived statistics and verification CSV/JSON files. Calling that operation read-only could lead a reader to overwrite delivered audit artifacts. The revised text requires a separate reproduction copy. The commands, scientific sources, model choices, source locks and raw experimental outputs are unchanged. No final experiment was rerun.
