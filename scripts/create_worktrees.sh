#!/usr/bin/env bash
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
PARENT="$(dirname "$ROOT")"
BASE="${BASE_BRANCH:-main}"
git worktree add -b v14/device   "$PARENT/energy-v14-device"   "$BASE"
git worktree add -b v14/market   "$PARENT/energy-v14-market"   "$BASE"
git worktree add -b v14/signal   "$PARENT/energy-v14-signal"   "$BASE"
git worktree add -b v14/physical "$PARENT/energy-v14-physical" "$BASE"
git worktree add -b v14/twin     "$PARENT/energy-v14-twin"     "$BASE"
git worktree list
