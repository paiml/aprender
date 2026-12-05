#!/usr/bin/env bash
# NIGHTLY-001 slice 1 (#8000, master #7073): the dogfood-nightly lane is retired.
# RED while any part of it remains: its workflow, its LAB guard, the release-tree
# helper that only its workflow ran, or a nightly_train.sh LANES row naming it.
# Usage: check_nightly_retired.sh [REPO_ROOT]
set -euo pipefail

ROOT="${1:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
fails=0

for p in \
  .github/workflows/dogfood-nightly.yml \
  scripts/check_dogfood_nightly_lab.sh \
  scripts/release/dogfood_night_sha.sh; do
  if [ -e "$ROOT/$p" ]; then
    echo "FAIL $p still present (NIGHTLY-001)"
    fails=$((fails + 1))
  fi
done

if grep -q 'dogfood-nightly\.yml' "$ROOT/scripts/release/nightly_train.sh"; then
  echo "FAIL scripts/release/nightly_train.sh LANES still names dogfood-nightly.yml"
  fails=$((fails + 1))
fi

if [ "$fails" -ne 0 ]; then
  echo "FAIL nightly-retired: $fails part(s) of dogfood-nightly remain"
  exit 1
fi
echo "PASS nightly-retired: dogfood-nightly is fully retired"
