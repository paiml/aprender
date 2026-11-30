#!/usr/bin/env bash
# release_prev_tag_test.sh — falsifier for scripts/release/prev_final_tag.sh (#7537).
#
# Measured: release-gates-nightly `reconcile` picked the previous tag by version
# sort, named v0.75.3 for v0.75.4, and failed "not an ancestor". release.yml takes
# the newest final tag that is an ancestor of the cut. This builds that topology
# in a scratch repo: v0.75.3 sits on a side branch that is never merged, so sort
# alone names it, and only the ancestor rule can name v0.75.0.
#
# Every case must be able to fail: case 1 is the regression (sort-only answer),
# case 2 is the negative (no ancestor tag -> refuse, rc 2), case 3 is the
# ordinary linear history.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script="$here/../release/prev_final_tag.sh"
[ -f "$script" ] || { echo "FAIL: $script missing"; exit 1; }
script="$(cd "$(dirname "$script")" && pwd)/$(basename "$script")"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q -b main .
git config user.email t@example.invalid
git config user.name test
git commit -q --allow-empty -m base
git tag v0.75.0

# side line: v0.75.3 is never merged into main (the 982ebfd shape)
git checkout -q -b side
git commit -q --allow-empty -m side
git tag v0.75.3
git checkout -q main

# main line: v0.75.4 is the cut; its ancestors include v0.75.0 but not v0.75.3
git commit -q --allow-empty -m main-work
git tag v0.75.4

fail=0
check() {
  local name="$1" want_rc="$2" want_out="$3"; shift 3
  local out rc=0
  out=$("$@" 2>/dev/null) || rc=$?
  if [ "$rc" -eq "$want_rc" ] && [ "$out" = "$want_out" ]; then
    echo "ok   $name (rc=$rc out='$out')"
  else
    echo "FAIL $name: want rc=$want_rc out='$want_out', got rc=$rc out='$out'"
    fail=1
  fi
}

# 1. regression: the sort-only rule answers 0.75.3, which is not an ancestor of the cut
check "non-ancestor v0.75.3 is skipped" 0 "0.75.0" bash "$script" 0.75.4 main

# 2. negative: nothing below 0.0.1 is an ancestor -> refuse, do not guess
check "no ancestor tag refuses rc 2" 2 "" bash "$script" 0.0.1 main

# 3. linear window: with the side line gone, the newest ancestor below is taken
git tag -d v0.75.3 >/dev/null
git tag v0.75.2 main~1 2>/dev/null || git tag v0.75.2 main^
check "linear: newest ancestor below v0.75.4 is v0.75.2" 0 "0.75.2" bash "$script" 0.75.4 main

exit "$fail"
