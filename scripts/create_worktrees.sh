#!/usr/bin/env bash
set -euo pipefail
# This helper creates new v14 branches from an explicitly reviewed local ref.
: "${BASE_BRANCH:?Set BASE_BRANCH to the reviewed local ref or commit}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(git -C "$SCRIPT_DIR/.." rev-parse --show-toplevel)"
BASE_COMMIT="$(git -C "$ROOT" rev-parse --verify --end-of-options "${BASE_BRANCH}^{commit}")"
WORKTREE_ROOT="$(dirname "$ROOT")/energy-v14-worktrees"
PROJECTS=(device market signal physical twin)
for project in "${PROJECTS[@]}"; do
    if git -C "$ROOT" show-ref --verify --quiet "refs/heads/v14/$project"; then
        echo "Branch already exists: v14/$project" >&2
        exit 1
    else
        status=$?
        if [[ "$status" -ne 1 ]]; then
            echo "Cannot check branch: v14/$project" >&2
            exit "$status"
        fi
    fi
    if [[ -e "$WORKTREE_ROOT/$project" || -L "$WORKTREE_ROOT/$project" ]]; then
        echo "Worktree destination already exists: $WORKTREE_ROOT/$project" >&2
        exit 1
    fi
done
for project in "${PROJECTS[@]}"; do
    git -C "$ROOT" worktree add -b "v14/$project" "$WORKTREE_ROOT/$project" "$BASE_COMMIT"
done
git -C "$ROOT" worktree list
